import csv
import sys
from pathlib import Path

import requests

# Parking Violations Issued - Fiscal Year 2026 (NYC Open Data, SODA API)
DATASET = "https://data.cityofnewyork.us/resource/pvqr-7yc4.json"
COLUMNS = [
    "summons_number",
    "issue_date",
    "violation_code",
    "violation_county",
    "violation_precinct",
    "violation_time",
    "vehicle_body_type",
    "vehicle_make",
    "plate_type",
    "registration_state",
    "vehicle_year",
    "issuing_agency",
]
PAGE_SIZE = 50_000
TOTAL_ROWS = 200_000
OUT = Path(__file__).parent / "data" / "violations.csv"


def fetch_page(offset):
    params = {
        "$select": ",".join(COLUMNS),
        "$limit": PAGE_SIZE,
        "$offset": offset,
        "$order": ":id",  # stable ordering so pages don't overlap
    }
    resp = requests.get(DATASET, params=params, timeout=120)
    resp.raise_for_status()
    return resp.json()


def main():
    OUT.parent.mkdir(exist_ok=True)
    rows_written = 0
    with OUT.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for offset in range(0, TOTAL_ROWS, PAGE_SIZE):
            page = fetch_page(offset)
            if not page:
                break
            writer.writerows(page)
            rows_written += len(page)
            print(f"fetched {rows_written:,} rows", flush=True)
    print(f"done -> {OUT} ({rows_written:,} rows)")


if __name__ == "__main__":
    sys.exit(main())
