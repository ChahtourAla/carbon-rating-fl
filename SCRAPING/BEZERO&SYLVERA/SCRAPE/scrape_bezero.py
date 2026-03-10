import requests
import csv
import math

# ------------- CONFIG -------------
URL = "https://bezerocarbonmarkets.com/api/query"

# 👇 put your real tokens here (from the curl you pasted)
RP_TOKEN = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhdWQiOiIzMjVlZ3AyZjUxNWRiYjB2MThnMXA5ZHY5YiIsImV4cCI6MTc2MTkzOTU2MiwianRpIjoiODUzZjNiOTktZGUxOS00MDhlLWE3MTQtYTA5MTU3Mzc5OTU1IiwiaWF0IjoxNzYxOTM1OTYyLCJpc3MiOiJodHRwczovL2NvZ25pdG8taWRwLmV1LXdlc3QtMi5hbWF6b25hd3MuY29tL2V1LXdlc3QtMl9hdmszcDRRNHkiLCJzdWIiOiIwN2ZjZTkwOS1iY2QyLTRiNjEtYTYwMi0zZTZiN2MyZTIzYjkiLCJ1c2VyIjp7Im5hbWUiOiIiLCJpZCI6ImU4MzhhN2FlLTk4YjMtNGQ5OS1iY2VjLTU0ZTNkODFkN2ZiMSIsInBpY3R1cmUiOiIiLCJlbWFpbCI6ImFsYS5jaGFodG91ci4xQGVucy5ldHNtdGwuY2EiLCJhdHRycyI6eyJjb21wYW55IjoiIiwiY3VycmVudF9zdWJfaWQiOiIwN2ZjZTkwOS1iY2QyLTRiNjEtYTYwMi0zZTZiN2MyZTIzYjkiLCJwaG9uZV9udW1iZXIiOiIifX0sIm5vLWF2YSI6dHJ1ZSwicHJvdiI6ImRpcmVjdCJ9.HTxcPtFiDcDxq7H-HRNNWjFq-qz0rgCh575PwpePVNY"
XSRF_TOKEN = "853f3b99-de19-408e-a714-a09157379955"

# how many per page — 50 is usually OK, if the API refuses, go back to 20
PAGE_SIZE = 50
OUTPUT_CSV = "bezero_projects.csv"
# ----------------------------------

# Same GraphQL query as your curl
GRAPHQL_QUERY = """
query ($filter: FilterInput, $pagination: PaginationInput, $sort: SortInput) {
  projectVersions(filter: $filter, pagination: $pagination, sort: $sort) {
    data {
      accreditorName
      countryIso
      creditType
      id
      inPortfolios
      name
      rating {
        status
        headline
        scaleVersion
        watched
        scores {
          additionality
          carbonAccounting
          permanence
          __typename
        }
        __typename
      }
      ratingEligibility
      sector
      sectorGroup
      startDate
      subSector
      __typename
    }
    pagination {
      page
      total
      totalItems
      __typename
    }
    __typename
  }
}
""".strip()

# headers — as close as possible to your curl, but cleaner
headers = {
    "accept": "*/*",
    "content-type": "application/json",
    "origin": "https://bezerocarbonmarkets.com",
    "referer": "https://bezerocarbonmarkets.com/projects",
    "user-agent": "Mozilla/5.0",
    "x-bezero-app-version": "6cce001",     # from your curl
    "x-xsrf-token": XSRF_TOKEN,
}

# cookies — requests likes them here
cookies = {
    "rp-token": RP_TOKEN,
    "XSRF-TOKEN": XSRF_TOKEN,
}

def fetch_page(page: int):
    payload = {
        "variables": {
            "filter": {},  # same as your curl
            "pagination": {"page": page, "pageSize": PAGE_SIZE},
            "sort": {"by": "RATING", "order": "ASC"},
        },
        "query": GRAPHQL_QUERY,
    }

    resp = requests.post(URL, json=payload, headers=headers, cookies=cookies)
    if resp.status_code != 200:
      raise RuntimeError(f"Request failed {resp.status_code}: {resp.text}")

    data = resp.json()
    return data["data"]["projectVersions"]

def flatten_project(p):
    # rating can be null, so we have to be safe
    rating = p.get("rating") or {}
    scores = rating.get("scores") or {}

    return {
        "id": p.get("id"),
        "name": p.get("name"),
        "accreditorName": p.get("accreditorName"),
        "countryIso": p.get("countryIso"),
        "creditType": p.get("creditType"),
        "rating_status": rating.get("status"),
        "rating_headline": rating.get("headline"),
        "rating_scaleVersion": rating.get("scaleVersion"),
        "rating_watched": rating.get("watched"),
        "score_additionality": scores.get("additionality"),
        "score_carbonAccounting": scores.get("carbonAccounting"),
        "score_permanence": scores.get("permanence"),
        "ratingEligibility": p.get("ratingEligibility"),
        "sector": p.get("sector"),
        "sectorGroup": p.get("sectorGroup"),
        "subSector": p.get("subSector"),
        "startDate": p.get("startDate"),
        # inPortfolios is an array → turn it into a string
        "inPortfolios": ",".join(p.get("inPortfolios") or []),
    }

def main():
    print("Getting first page to know totals...")
    first = fetch_page(1)
    pagination = first["pagination"]
    total_items = pagination["totalItems"]
    total_pages = math.ceil(total_items / PAGE_SIZE)

    print(f"Total items: {total_items}")
    print(f"Total pages (pageSize={PAGE_SIZE}): {total_pages}")

    # open CSV
    fieldnames = [
        "id",
        "name",
        "accreditorName",
        "countryIso",
        "creditType",
        "rating_status",
        "rating_headline",
        "rating_scaleVersion",
        "rating_watched",
        "score_additionality",
        "score_carbonAccounting",
        "score_permanence",
        "ratingEligibility",
        "sector",
        "sectorGroup",
        "subSector",
        "startDate",
        "inPortfolios",
    ]
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        # write first page
        for p in first["data"]:
            writer.writerow(flatten_project(p))

        # loop over the rest
        for page in range(2, total_pages + 1):
            print(f"Fetching page {page}/{total_pages} ...")
            res = fetch_page(page)
            for p in res["data"]:
                writer.writerow(flatten_project(p))

    print(f"Done. Wrote {OUTPUT_CSV}")

if __name__ == "__main__":
    main()
