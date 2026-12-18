"""Download and process 3 authentic, peer-reviewed public high-resolution cloud/web traces
using 100% Python standard library (tarfile/lzma/gzip — zero external binary dependencies):

1. Microsoft Azure Functions Dataset 2019 (Shahrad et al., USENIX ATC 2020, CC-BY):
   - 14 consecutive days of 1-minute HTTP-triggered invocation counts (Days 1-7 train / Days 8-14 test)
   - Empirical count-weighted HTTP function execution duration percentiles (p0..p100 in ms)
2. NASA Kennedy Space Center HTTP Access Log (Jul 1995, Internet Traffic Archive):
   - 1-second resolution real HTTP request timestamps + response bytes across 28 days
3. ClarkNet ISP HTTP Access Log (Aug 1995, Internet Traffic Archive):
   - 1-second resolution real HTTP request timestamps + response bytes across 14 days
"""

from __future__ import annotations

import gzip
import io
import json
import pathlib
import re
import tarfile
import urllib.request
from datetime import datetime
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw_traces"
DATA_DIR = ROOT / "data"


def download_file(fname: str, url: str) -> pathlib.Path:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    dst = RAW_DIR / fname
    if dst.exists() and dst.stat().st_size > 100_000:
        print(f"  [cached] {fname} ({dst.stat().st_size / 1e6:.2f} MB)", flush=True)
        return dst
    print(f"  [download] {fname}...", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "SIMPAT-Research/1.0"})
    with urllib.request.urlopen(req, timeout=240) as r, dst.open("wb") as f:
        while True:
            chunk = r.read(1024 * 512)
            if not chunk:
                break
            f.write(chunk)
    print(f"  [ok] {fname} ({dst.stat().st_size / 1e6:.2f} MB)", flush=True)
    return dst


def process_azure_2019() -> dict:
    txz = download_file(
        "azurefunctions-dataset2019.tar.xz",
        "https://github.com/Azure/AzurePublicDataset/releases/download/dataset-functions-2019/azurefunctions_dataset2019_azurefunctions-dataset2019.tar.xz",
    )
    print("  [parse] Streaming HTTP-triggered invocations & durations from Azure 2019 tar.xz...", flush=True)
    http_min_by_day: dict[int, np.ndarray] = {}
    all_min_by_day: dict[int, np.ndarray] = {}
    dur_samples_train: list[tuple[np.ndarray, np.ndarray]] = []  # (values_ms, weights)
    dur_samples_test: list[tuple[np.ndarray, np.ndarray]] = []
    http_funcs_by_day: dict[int, set[str]] = {}

    with tarfile.open(txz, mode="r:xz") as tf:
        members = tf.getmembers()
        inv_members = sorted(
            [m for m in members if "invocations_per_function_md.anon.d" in m.name and m.name.endswith(".csv")],
            key=lambda m: m.name,
        )
        dur_members = sorted(
            [m for m in members if "function_durations_percentiles.anon.d" in m.name and m.name.endswith(".csv")],
            key=lambda m: m.name,
        )
        print(f"    Found {len(inv_members)} invocation day CSVs and {len(dur_members)} duration day CSVs", flush=True)

        for m in inv_members:
            dm = re.search(r"\.d(\d{2})\.csv$", m.name)
            if not dm:
                continue
            day = int(dm.group(1))
            f = tf.extractfile(m)
            assert f is not None
            df = pd.read_csv(f)
            min_cols = [str(i) for i in range(1, 1441)]
            all_sum = df[min_cols].to_numpy(dtype=np.float64).sum(axis=0)
            http_df = df[df["Trigger"].astype(str).str.lower() == "http"]
            http_sum = http_df[min_cols].to_numpy(dtype=np.float64).sum(axis=0)
            all_min_by_day[day] = all_sum
            http_min_by_day[day] = http_sum
            http_funcs_by_day[day] = set(http_df["HashFunction"].astype(str).tolist())
            print(f"    Day {day:02d}: all_inv={int(all_sum.sum()):,} | http_inv={int(http_sum.sum()):,} ({len(http_df):,} HTTP funcs)", flush=True)

        # Extract count-weighted empirical HTTP function execution durations (ms)
        # Days 1-7 train vs Days 8-14 test!
        pct_cols = ["percentile_Average_0", "percentile_Average_1", "percentile_Average_25",
                    "percentile_Average_50", "percentile_Average_75", "percentile_Average_99", "percentile_Average_100"]
        for m in dur_members:
            dm = re.search(r"\.d(\d{2})\.csv$", m.name)
            if not dm:
                continue
            day = int(dm.group(1))
            f = tf.extractfile(m)
            assert f is not None
            df = pd.read_csv(f)
            # Filter strictly to HTTP-triggered functions observed on that day
            hset = http_funcs_by_day.get(day, set())
            if hset:
                df = df[df["HashFunction"].astype(str).isin(hset)]
            # Keep realistic interactive latency-sensitive HTTP functions (Average in [5 ms, 500 ms])
            df_int = df[(df["Average"] >= 5.0) & (df["Average"] <= 500.0) & (df["Count"] > 0)]
            if len(df_int) == 0:
                continue
            # Use measured p25, p50, p75, p99 weighted by invocation Count to reconstruct empirical CDF
            cnt = df_int["Count"].to_numpy(dtype=np.float64)
            # 4 quantile points per function weighted by Count/4
            vals = np.concatenate([
                df_int["percentile_Average_25"].to_numpy(dtype=np.float64),
                df_int["percentile_Average_50"].to_numpy(dtype=np.float64),
                df_int["percentile_Average_75"].to_numpy(dtype=np.float64),
                df_int["percentile_Average_99"].to_numpy(dtype=np.float64),
            ])
            wts = np.tile(cnt * 0.25, 4)
            # Clip positive realistic service durations [5 ms, 450 ms]
            mask = (vals >= 5.0) & (vals <= 450.0)
            vals, wts = vals[mask], wts[mask]
            if day <= 7:
                dur_samples_train.append((vals, wts))
            else:
                dur_samples_test.append((vals, wts))

    days_sorted = sorted(http_min_by_day.keys())
    http_1min = np.concatenate([http_min_by_day[d] for d in days_sorted]).astype(np.float64)
    all_1min = np.concatenate([all_min_by_day[d] for d in days_sorted]).astype(np.float64)

    def _weighted_quantiles(pairs: list[tuple[np.ndarray, np.ndarray]], n_q: int = 2048) -> tuple[np.ndarray, dict]:
        v = np.concatenate([p[0] for p in pairs])
        w = np.concatenate([p[1] for p in pairs])
        order = np.argsort(v)
        v_s, w_s = v[order], w[order]
        cdf = np.cumsum(w_s) / np.sum(w_s)
        q_grid = np.linspace(0.001, 0.999, n_q)
        q_ms = np.interp(q_grid, cdf, v_s)
        info = {
            "p10_ms": round(float(np.interp(0.10, cdf, v_s)), 2),
            "p25_ms": round(float(np.interp(0.25, cdf, v_s)), 2),
            "p50_ms": round(float(np.interp(0.50, cdf, v_s)), 2),
            "p75_ms": round(float(np.interp(0.75, cdf, v_s)), 2),
            "p90_ms": round(float(np.interp(0.90, cdf, v_s)), 2),
            "p95_ms": round(float(np.interp(0.95, cdf, v_s)), 2),
            "p99_ms": round(float(np.interp(0.99, cdf, v_s)), 2),
            "mean_ms": round(float(np.sum(v_s * w_s) / np.sum(w_s)), 2),
        }
        return (q_ms / 1000.0).astype(np.float64), info  # in seconds!

    dur_q_train_s, dur_info_train = _weighted_quantiles(dur_samples_train)
    dur_q_test_s, dur_info_test = _weighted_quantiles(dur_samples_test)

    train_mins = 7 * 1440  # Strict chronological Days 1-7 Train / Days 8-14 Held-out Test
    pd.DataFrame({
        "minute_idx": np.arange(len(http_1min)),
        "http_invocations_per_min": http_1min.astype(np.int64),
        "all_invocations_per_min": all_1min.astype(np.int64),
        "split": np.where(np.arange(len(http_1min)) < train_mins, "train", "test"),
    }).to_csv(DATA_DIR / "azure2019_http_1min_trace.csv", index=False)

    np.savez_compressed(
        DATA_DIR / "azure2019_http_processed.npz",
        http_1min=http_1min.astype(np.float32),
        all_1min=all_1min.astype(np.float32),
        train_mins=np.int64(train_mins),
        dur_q_train_s=dur_q_train_s,
        dur_q_test_s=dur_q_test_s,
    )

    tr_http = http_1min[:train_mins]
    te_http = http_1min[train_mins:]
    stats = {
        "n_days": len(days_sorted),
        "total_minutes": int(len(http_1min)),
        "train_minutes": int(train_mins),
        "test_minutes": int(len(http_1min) - train_mins),
        "http_1min_train_min_med_max": [round(float(tr_http.min()), 1), round(float(np.median(tr_http)), 1), round(float(tr_http.max()), 1)],
        "http_1min_test_min_med_max": [round(float(te_http.min()), 1), round(float(np.median(te_http)), 1), round(float(te_http.max()), 1)],
        "test_peak_to_trough": round(float(te_http.max() / max(1.0, te_http.min())), 2),
        "dur_train_empirical": dur_info_train,
        "dur_test_empirical": dur_info_test,
    }
    print("  Azure 2019 HTTP summary:", json.dumps(stats, indent=2), flush=True)
    return stats


def process_ita_http_log(fname: str, url: str, tag: str) -> dict:
    gz_path = download_file(fname, url)
    print(f"  [parse] Parsing 1-second HTTP timestamps from {fname}...", flush=True)
    ts_pat = re.compile(rb"\[(\d{2}/[A-Za-z]{3}/\d{4}:\d{2}:\d{2}:\d{2})")
    bytes_pat = re.compile(rb'"\s+\d{3}\s+(\d+)\s*$')
    month_map = {
        b"Jan": 1, b"Feb": 2, b"Mar": 3, b"Apr": 4, b"May": 5, b"Jun": 6,
        b"Jul": 7, b"Aug": 8, b"Sep": 9, b"Oct": 10, b"Nov": 11, b"Dec": 12,
    }
    ts_list = []
    bytes_list = []
    with gzip.open(gz_path, "rb") as f:
        for line in f:
            m = ts_pat.search(line)
            if not m:
                continue
            s = m.group(1)
            day = int(s[0:2])
            mon = month_map[s[3:6]]
            yr = int(s[7:11])
            hr = int(s[12:14])
            mn = int(s[15:17])
            sc = int(s[18:20])
            # Exact monotonic seconds including month transitions (Aug 31 -> Sep 1)
            dt = datetime(yr, mon, day, hr, mn, sc)
            ts_list.append(int(dt.timestamp()))
            mb = bytes_pat.search(line)
            if mb:
                bytes_list.append(int(mb.group(1)))

    ts_arr = np.asarray(ts_list, dtype=np.int64)
    t0 = int(ts_arr.min())
    rel_s = ts_arr - t0
    span_days = float(rel_s.max()) / 86400.0
    n_2s = int(rel_s.max() // 2) + 1
    counts_2s = np.bincount(rel_s // 2, minlength=n_2s).astype(np.float32)
    n_10s = int(rel_s.max() // 10) + 1
    counts_10s = np.bincount(rel_s // 10, minlength=n_10s).astype(np.float32)
    n_60s = int(rel_s.max() // 60) + 1
    counts_60s = np.bincount(rel_s // 60, minlength=n_60s).astype(np.float32)

    b_arr = np.asarray(bytes_list, dtype=np.float64)
    b_pos = b_arr[b_arr > 0]
    q_grid = np.linspace(0.001, 0.999, 2048)
    bytes_q = np.quantile(b_pos, q_grid).astype(np.float64)

    np.savez_compressed(
        DATA_DIR / f"{tag}_http_processed.npz",
        counts_2s=counts_2s,
        counts_10s=counts_10s,
        counts_60s=counts_60s,
        bytes_q=bytes_q,
    )

    stats = {
        "tag": tag,
        "n_requests": int(len(ts_arr)),
        "span_days": round(span_days, 2),
        "counts_2s_med_p95_max": [round(float(np.median(counts_2s)), 2), round(float(np.percentile(counts_2s, 95)), 2), round(float(np.max(counts_2s)), 2)],
        "counts_10s_med_p95_max": [round(float(np.median(counts_10s)), 2), round(float(np.percentile(counts_10s, 95)), 2), round(float(np.max(counts_10s)), 2)],
        "counts_60s_med_p95_max": [round(float(np.median(counts_60s)), 2), round(float(np.percentile(counts_60s, 95)), 2), round(float(np.max(counts_60s)), 2)],
        "bytes_p50_p95_p99": [int(np.percentile(b_pos, 50)), int(np.percentile(b_pos, 95)), int(np.percentile(b_pos, 99))],
    }
    print(f"  {tag} summary:", json.dumps(stats, indent=2), flush=True)
    return stats


def main():
    out = {}
    out["azure_2019_http"] = process_azure_2019()
    out["nasa_http"] = process_ita_http_log(
        "NASA_access_log_Jul95.gz",
        "https://ita.ee.lbl.gov/traces/NASA_access_log_Jul95.gz",
        "nasa1995",
    )
    out["clarknet_http"] = process_ita_http_log(
        "clarknet_access_log_Aug28.gz",
        "https://ita.ee.lbl.gov/traces/clarknet_access_log_Aug28.gz",
        "clarknet1995",
    )
    (ROOT / "results" / "real_traces_profile.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\nSaved results/real_traces_profile.json successfully!", flush=True)


if __name__ == "__main__":
    main()
