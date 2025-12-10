# renoster_fetch.py
# Usage:
#   Set RENOSTER_API_KEY, then:
#     python renoster_fetch.py                -> fetches all v2 scores to CSV
#     python renoster_fetch.py ACR114         -> also prints details for that project ID

import os
import sys
import csv
import requests

API_KEY = os.environ.get("RENOSTER_API_KEY")
if not API_KEY:
    raise SystemExit("Missing RENOSTER_API_KEY. Please set it in your environment.")

BASE = "https://api.renoster.co"
HEADERS = {"Authorization": f"Bearer {API_KEY}", "Accept": "application/json"}

def list_v2_review_scores():
    url = f"{BASE}/v2/review-scores"
    r = requests.get(url, headers=HEADERS, timeout=60)
    if r.status_code >= 400:
        raise SystemExit(f"Error {r.status_code} from {url}: {r.text}")
    return r.json()

def get_project_review(project_id: str):
    url = f"{BASE}/review-scores/{project_id}"
    r = requests.get(url, headers=HEADERS, timeout=60)
    if r.status_code >= 400:
        raise SystemExit(f"Error {r.status_code} from {url}: {r.text}")
    return r.json()

def write_csv(rows, path="renoster_v2_review_scores.csv"):
    # Keep a stable, tidy set of columns (extras ignored if API adds fields)
    fields = [
        "id","name","baseRating","proRating",
        "registry","type","country","continent","url","ratingDescription"
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for row in rows:
            w.writerow(row)
    return path

def main():
    print("Fetching v2 review scores…")
    v2 = list_v2_review_scores()
    print(f"Fetched {len(v2)} rows")

    out = write_csv(v2)
    print(f"Saved: {out}")

    # Optional: show first few rows for quick sanity check
    for i, row in enumerate(v2[:5], 1):
        print(f"{i}. {row.get('id')} | {row.get('name')} | {row.get('baseRating')} | pro={row.get('proRating')}")

    # If a project ID arg was provided, fetch details too
    if len(sys.argv) > 1:
        project_id = sys.argv[1]
        print(f"\nFetching details for project {project_id}…")
        details = get_project_review(project_id)
        if details:
            print("Details (first object):")
            print(details[0])
        else:
            print("No details returned.")

if __name__ == "__main__":
    main()
