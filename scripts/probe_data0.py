import json
import urllib.request
import urllib.error


def probe(name: str, url: str, head_only: bool = False, read_bytes: int = 0) -> None:
    try:
        method = "HEAD" if head_only else "GET"
        headers = {"User-Agent": "SIMPAT-Research-Audit/1.0"}
        if read_bytes > 0:
            headers["Range"] = f"bytes=0-{read_bytes - 1}"
        req = urllib.request.Request(url, method=method, headers=headers)
        with urllib.request.urlopen(req, timeout=15) as resp:
            clen = resp.headers.get("Content-Length", "?")
            crange = resp.headers.get("Content-Range", "")
            extra = ""
            if not head_only:
                raw = resp.read(read_bytes if read_bytes > 0 else 65536)
                if name == "PyPI_SimPy":
                    d = json.loads(raw.decode("utf-8"))
                    extra = f"version={d['info']['version']}"
                elif name.endswith("_Repo"):
                    d = json.loads(raw.decode("utf-8"))
                    extra = "files=" + str([x["name"] for x in d[:15]])
                elif name.endswith("_MD"):
                    txt = raw.decode("utf-8", errors="ignore")
                    urls = [ln.strip() for ln in txt.splitlines() if "http" in ln or "blob.core" in ln or "end_timestamp" in ln or "duration" in ln][:8]
                    extra = " | ".join(urls)
                elif name.startswith("Zenodo_"):
                    d = json.loads(raw.decode("utf-8"))
                    hits = []
                    for h in d.get("hits", {}).get("hits", []):
                        fs = [(f["key"], round(f["size"] / 1e6, 2)) for f in h.get("files", [])[:3]]
                        hits.append((h["id"], h["metadata"].get("title", "")[:60], fs))
                    extra = str(hits)
                elif read_bytes > 0:
                    lines = raw.decode("utf-8", errors="ignore").splitlines()[:4]
                    extra = "HEAD_LINES=" + str(lines)
            print(f"OK   | {name:30s} | HTTP {resp.status} | len={clen} {crange} | {extra}")
    except Exception as e:
        print(f"FAIL | {name:30s} | {type(e).__name__}: {str(e)[:120]}")


def main():
    probe("PyPI_SimPy", "https://pypi.org/pypi/simpy/json")
    probe("AzurePublicDataset_Repo", "https://api.github.com/repos/Azure/AzurePublicDataset/contents")
    probe("AzureFunc2021_MD", "https://raw.githubusercontent.com/Azure/AzurePublicDataset/master/AzureFunctionsInvocationTrace2021.md")
    probe("AzureFunc2019_MD", "https://raw.githubusercontent.com/Azure/AzurePublicDataset/master/AzureFunctionsDataset2019.md")
    probe("AzureFunc2021_Blob_Sample", "https://azurepublicdatasettraces.blob.core.windows.net/azurepublicdatasetv2/azurefunctions_dataset2021/AzureFunctionsInvocationTraceForTwoWeeksJan2021.txt", read_bytes=512)
    probe("AzureFunc2021_Blob2_Sample", "https://azurecloudpublicdataset2.blob.core.windows.net/azurepublicdatasetv2/azurefunctions_dataset2021/AzureFunctionsInvocationTraceForTwoWeeksJan2021.txt", read_bytes=512)
    probe("AzureFunc2019_Blob_HEAD", "https://azurecloudpublicdataset2.blob.core.windows.net/azurepublicdatasetv2/azurefunctions_dataset2019/azurefunctions-dataset2019.tar.xz", head_only=True)
    probe("Alibaba_ClusterData_Repo", "https://api.github.com/repos/alibaba/clusterdata/contents")
    probe("Alibaba_Microservice_MD", "https://raw.githubusercontent.com/alibaba/clusterdata/master/cluster-trace-microservices-v2021/README.md")
    probe("Google_ClusterData_Repo", "https://api.github.com/repos/google/cluster-data/contents")
    probe("NASA_HTTP_ITA_HEAD", "https://ita.ee.lbl.gov/traces/NASA_access_log_Jul95.gz", head_only=True)
    probe("ClarkNet_HTTP_ITA_HEAD", "https://ita.ee.lbl.gov/traces/clarknet_access_log_Aug28.gz", head_only=True)
    probe("Calgary_HTTP_ITA_HEAD", "https://ita.ee.lbl.gov/traces/calgary_access_log.gz", head_only=True)
    probe("Zenodo_Serverless", "https://zenodo.org/api/records?q=azure+functions+trace&size=4")
    probe("Zenodo_HTTP_WebTrace", "https://zenodo.org/api/records?q=HTTP+server+request+trace+latency&size=4")


if __name__ == "__main__":
    main()
