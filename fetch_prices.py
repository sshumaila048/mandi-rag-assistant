"""
fetch_prices.py  -  run this on a computer that is IN INDIA (your Mumbai laptop).
It calls the data.gov.in mandi-price API and saves the result as latest_prices.csv.
Then you upload latest_prices.csv to your GitHub repo and the cloud app reads it.
"""
import os
import sys
import time
from datetime import datetime

import pandas as pd
import requests

RESOURCE_ID = "9ef84268-d588-465a-a308-a864a43d0070"  # Current Daily Price of Various Commodities (Mandi)
URL = f"https://api.data.gov.in/resource/{RESOURCE_ID}"
STATE = "Maharashtra"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36",
    "Accept": "application/json",
}


def get_page(api_key, offset, limit=500):
    params = {"api-key": api_key, "format": "json", "offset": offset, "limit": limit, "filters[state]": STATE}
    last = "unknown"
    for attempt in range(1, 4):
        t0 = time.time()
        try:
            r = requests.get(URL, params=params, headers=HEADERS, timeout=(15, 180))
            r.raise_for_status()
            data = r.json()
            print(f"  ok in {time.time() - t0:.1f}s")
            return data
        except Exception as e:
            # print only the error type / status code, never the URL (it contains your key)
            code = getattr(getattr(e, "response", None), "status_code", "")
            last = f"{type(e).__name__} {code}".strip()
            print(f"  attempt {attempt} failed after {time.time() - t0:.1f}s: {last}")
            if attempt < 3:
                time.sleep(20 * attempt)
    raise RuntimeError(f"All 3 attempts failed ({last})")


def main():
    key = os.environ.get("DATA_GOV_API_KEY") or input("Paste your data.gov.in API key (not saved anywhere): ").strip()
    records, offset = [], 0
    while True:
        print(f"Fetching records from offset {offset} ...")
        data = get_page(key, offset)
        batch = data.get("records", [])
        total = int(data.get("total", 0) or 0)
        records += batch
        offset += len(batch)
        if not batch or offset >= total or offset >= 5000:
            break
    if not records:
        print("The API answered but returned 0 records. Nothing saved.")
        sys.exit(1)
    df = pd.DataFrame(records)
    df.columns = [c.strip().lower() for c in df.columns]
    df["fetched_at"] = datetime.now().strftime("%Y-%m-%d %H:%M")
    df.to_csv("latest_prices.csv", index=False)
    print(f"\nSAVED latest_prices.csv  -  {len(df)} records")
    print("Columns:", list(df.columns))
    print(df.head(3).to_string())


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("\nFAILED:", e)
        sys.exit(1)
