import csv
import time
import json
import requests

# ============================================
# ⬇️ PASTE FRESH TOKENS FROM DEVTOOLS
RP_TOKEN = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhdWQiOiIzMjVlZ3AyZjUxNWRiYjB2MThnMXA5ZHY5YiIsImV4cCI6MTc2MTkzOTU2MiwianRpIjoiODUzZjNiOTktZGUxOS00MDhlLWE3MTQtYTA5MTU3Mzc5OTU1IiwiaWF0IjoxNzYxOTM1OTYyLCJpc3MiOiJodHRwczovL2NvZ25pdG8taWRwLmV1LXdlc3QtMi5hbWF6b25hd3MuY29tL2V1LXdlc3QtMl9hdmszcDRRNHkiLCJzdWIiOiIwN2ZjZTkwOS1iY2QyLTRiNjEtYTYwMi0zZTZiN2MyZTIzYjkiLCJ1c2VyIjp7Im5hbWUiOiIiLCJpZCI6ImU4MzhhN2FlLTk4YjMtNGQ5OS1iY2VjLTU0ZTNkODFkN2ZiMSIsInBpY3R1cmUiOiIiLCJlbWFpbCI6ImFsYS5jaGFodG91ci4xQGVucy5ldHNtdGwuY2EiLCJhdHRycyI6eyJjb21wYW55IjoiIiwiY3VycmVudF9zdWJfaWQiOiIwN2ZjZTkwOS1iY2QyLTRiNjEtYTYwMi0zZTZiN2MyZTIzYjkiLCJwaG9uZV9udW1iZXIiOiIifX0sIm5vLWF2YSI6dHJ1ZSwicHJvdiI6ImRpcmVjdCJ9.HTxcPtFiDcDxq7H-HRNNWjFq-qz0rgCh575PwpePVNY"
XSRF_TOKEN = "853f3b99-de19-408e-a714-a09157379955"
# ============================================

API_URL = "https://bezerocarbonmarkets.com/api/query"
APP_VERSION = "3ceef39"   # from your browser request
INPUT_CSV = "bezero_projects.csv"
OUTPUT_CSV = "bezero_project_details.csv"
SLEEP_SECONDS = 0.15

# We call: project(bzpid: $id)
# and we DO NOT ask for threeFactorRating
DETAIL_QUERY = """
query ($id: ID!) {
  project(bzpid: $id) {
    id
    registryId
    name
    description
    accreditorName
    countryIso
    creditType

    datasets

    ccpEligibility {
      judgement
      source
    }

    corsiaEligibility {
      pilot
      phase1
      source
    }

    credits {
      issued
      retired
      remaining
    }

    rating {
      status
    }

    vintage {
      startDate
      endDate
    }

    summaryAnalysis
    sector
    sectorGroup
    subSector
    startDate
  }
}
""".strip()


def fetch_one(session: requests.Session, project_id: str):
    """Call BeZero API exactly like the web app, for one project."""
    headers = {
        "accept": "*/*",
        "content-type": "application/json",
        "origin": "https://bezerocarbonmarkets.com",
        "referer": f"https://bezerocarbonmarkets.com/projects/{project_id}",
        "user-agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
        "x-bezero-app-version": APP_VERSION,
        "x-xsrf-token": XSRF_TOKEN,
    }
    cookies = {
        "rp-token": RP_TOKEN,
        "XSRF-TOKEN": XSRF_TOKEN,
    }
    payload = {
        "query": DETAIL_QUERY,
        "variables": {"id": project_id},
    }

    try:
        resp = session.post(
            API_URL,
            json=payload,
            headers=headers,
            cookies=cookies,
            timeout=35,
        )
    except Exception as e:
        print(f"[ERR] {project_id} → request error: {e}")
        return None

    if resp.status_code == 401:
        print(f"[401] {project_id} → refresh rp-token + XSRF-TOKEN.")
        return None

    if resp.status_code == 422:
        print(f"[422] {project_id} → {resp.text[:200]}")
        return None

    if resp.status_code != 200:
        print(f"[WARN] {project_id} → HTTP {resp.status_code}: {resp.text[:200]}")
        return None

    data = resp.json()
    if "errors" in data:
        print(f"[WARN] {project_id} → GraphQL errors: {data['errors']}")
        return None

    return data["data"]["project"]


def main():
    # 1) read base CSV (the one with all projects)
    with open(INPUT_CSV, "r", encoding="utf-8", newline="") as f:
        base_rows = list(csv.DictReader(f))

    # 2) columns:
    #    - keep original columns from your CSV
    #    - add NEW columns WITHOUT "detail"
    base_cols = list(base_rows[0].keys())
    extra_cols = [
        "description",
        "registry_id",
        "credits_remaining",
        "credits_issued",
        "credits_retired",
        "vintage_start",
        "vintage_end",
        "summary_analysis",
        "datasets",
        "ccp_eligibility_judgement",
        "ccp_eligibility_source",
        "corsia_eligibility_pilot",
        "corsia_eligibility_phase1",
        "corsia_eligibility_source",
        "rating_status",
        "sector",
        "sector_group",
        "sub_sector",
        "start_date",
    ]
    out_cols = base_cols + extra_cols

    session = requests.Session()

    # 3) write output CSV
    with open(OUTPUT_CSV, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=out_cols)
        writer.writeheader()

        total = len(base_rows)
        for idx, row in enumerate(base_rows, start=1):
            project_id = row["id"]  # in your CSV this is the BeZero project id / registry id
            print(f"[{idx}/{total}] {project_id}")

            proj = fetch_one(session, project_id)

            if proj:
                credits = proj.get("credits") or {}
                vintage = proj.get("vintage") or {}
                ccp = proj.get("ccpEligibility") or {}
                corsia = proj.get("corsiaEligibility") or {}
                rating = proj.get("rating") or {}

                row["description"] = proj.get("description") or ""
                row["registry_id"] = proj.get("registryId") or ""
                row["credits_remaining"] = credits.get("remaining") or ""
                row["credits_issued"] = credits.get("issued") or ""
                row["credits_retired"] = credits.get("retired") or ""
                row["vintage_start"] = vintage.get("startDate") or ""
                row["vintage_end"] = vintage.get("endDate") or ""
                row["summary_analysis"] = proj.get("summaryAnalysis") or ""
                row["datasets"] = ",".join(proj.get("datasets") or [])
                row["ccp_eligibility_judgement"] = ccp.get("judgement") or ""
                row["ccp_eligibility_source"] = ccp.get("source") or ""
                row["corsia_eligibility_pilot"] = corsia.get("pilot") or ""
                row["corsia_eligibility_phase1"] = corsia.get("phase1") or ""
                row["corsia_eligibility_source"] = corsia.get("source") or ""
                row["rating_status"] = rating.get("status") or ""
                row["sector"] = proj.get("sector") or ""
                row["sector_group"] = proj.get("sectorGroup") or ""
                row["sub_sector"] = proj.get("subSector") or ""
                row["start_date"] = proj.get("startDate") or ""
            else:
                # if request failed → keep base row, but empty extra fields
                row["description"] = ""
                row["registry_id"] = ""
                row["credits_remaining"] = ""
                row["credits_issued"] = ""
                row["credits_retired"] = ""
                row["vintage_start"] = ""
                row["vintage_end"] = ""
                row["summary_analysis"] = ""
                row["datasets"] = ""
                row["ccp_eligibility_judgement"] = ""
                row["ccp_eligibility_source"] = ""
                row["corsia_eligibility_pilot"] = ""
                row["corsia_eligibility_phase1"] = ""
                row["corsia_eligibility_source"] = ""
                row["rating_status"] = ""
                row["sector"] = ""
                row["sector_group"] = ""
                row["sub_sector"] = ""
                row["start_date"] = ""

            writer.writerow(row)
            time.sleep(SLEEP_SECONDS)

    print(f"✅ done → {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
