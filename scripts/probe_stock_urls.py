#!/usr/bin/env python3
"""See which public stock sources this machine can reach."""
import urllib.request

UA = "Mozilla/5.0 (research; nutri-range-opt-survey)"
URLS = [
    "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/master/data/constituents.csv",
    "https://query1.finance.yahoo.com/v8/finance/chart/AAPL?interval=1mo&range=1y",
    "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_CSV.zip",
    "https://www.sec.gov/files/company_tickers.json",
    "https://en.wikipedia.org/api/rest_v1/page/html/List_of_S%26P_500_companies",
]
for url in URLS:
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "*/*"})
    try:
        with urllib.request.urlopen(req, timeout=25) as resp:
            body = resp.read(200)
            print(resp.status, len(body), url[:70], flush=True)
    except Exception as exc:  # noqa: BLE001
        print("FAIL", type(exc).__name__, exc, url[:70], flush=True)
