#!/usr/bin/env python3
# scrape_calyx_projects.py
#
# Fetch ALL projects from https://platform.calyxglobal.com/project/search
# and save them to calyx_projects.csv

import csv
import json
import time
import requests

BASE_URL = "https://platform.calyxglobal.com/project/search"

# 🔐 put your real token here or in an env var
AUTH_TOKEN = "Bearer eyJ0eXAiOiJKV1QiLCJhbGciOiJSUzI1NiIsImtpZCI6ImI5NmFlZjJmLTA4MjYtNGI1Ni1iZDhiLTcxYzk5YzBkYTZjNyJ9.eyJzdWIiOiJhNWVkZDJmMy1kZWFiLTQzYzYtOGQ5Ni1hYjI3ZjVjMDM4ZDkiLCJpYXQiOjE3NjIwMzMwNDYsImV4cCI6MTc2MjAzNDg0NiwidXNlcl9pZCI6ImE1ZWRkMmYzLWRlYWItNDNjNi04ZDk2LWFiMjdmNWMwMzhkOSIsImlzcyI6Imh0dHBzOi8vYXV0aC5jYWx5eGdsb2JhbC5jb20iLCJlbWFpbCI6ImFsYS5jaGFodG91ci4xQGVucy5ldHNtdGwuY2EiLCJmaXJzdF9uYW1lIjoiQUxBIiwibGFzdF9uYW1lIjoiQ0hBSFRPVVIiLCJvcmdfaWRfdG9fb3JnX21lbWJlcl9pbmZvIjp7IjhiYWMyMWYwLWZkMjUtNDViMS04NzM0LWE2YmI0NzgyZjkxYiI6eyJvcmdfaWQiOiI4YmFjMjFmMC1mZDI1LTQ1YjEtODczNC1hNmJiNDc4MmY5MWIiLCJvcmdfbmFtZSI6IkV0cyIsInVybF9zYWZlX29yZ19uYW1lIjoiZXRzIiwib3JnX21ldGFkYXRhIjp7ImZyZWVtaXVtIjp0cnVlLCJzdWJzY3JpcHRpb25fZW5kX2RhdGUiOiIyMDM1LTAxLTAxIiwic3Vic2NyaXB0aW9uX3N0YXJ0X2RhdGUiOiIyMDI1LTA5LTE2In0sInVzZXJfcm9sZSI6ImZyZWVtaXVtIiwiaW5oZXJpdGVkX3VzZXJfcm9sZXNfcGx1c19jdXJyZW50X3JvbGUiOlsiZnJlZW1pdW0iXSwib3JnX3JvbGVfc3RydWN0dXJlIjoibXVsdGlfcm9sZSIsImFkZGl0aW9uYWxfcm9sZXMiOlsiZnJlZW1pdW0iXSwidXNlcl9wZXJtaXNzaW9ucyI6WyJwbGF0Zm9ybTpkZWVwX2RpdmVfYWNjZXNzIiwicGxhdGZvcm06cmF0aW5nX2FjY2VzcyIsInBsYXRmb3JtOnN1bW1hcnlfYWNjZXNzIiwicGxhdGZvcm06ZnJlZW1pdW1fYWNjZXNzIl19fSwicHJvcGVydGllcyI6eyJzdWJzY3JpcHRpb25fc3RhcnRfZGF0ZSI6IjIwMjUtMDktMTYiLCJjb21wYW55X3R5cGUiOiJvdGhlciIsInBpY3R1cmVfdXJsIjoiaHR0cHM6Ly9pbWcucHJvcGVsYXV0aC5jb20vMmEyN2QyMzctZGI4Yy00ZjgyLTg0ZmItNTgyNGRmYWVkYzg3LnBuZyIsImxhc3RfdmVyaWZpZWRfYXQiOiIyMDM1LTAxLTAxIiwidXNlcl9jYXRlZ29yeSI6Ik90aGVyIiwic3Vic2NyaXB0aW9uX2VuZF9kYXRlIjoiMjAzNS0wMS0wMSJ9LCJsb2dpbl9tZXRob2QiOnsibG9naW5fbWV0aG9kIjoicGFzc3dvcmQifX0.godOdc8Qf-XpyT3MkigeyDNR4YYu4LoZmFJCW92xfrbMYgicx_2YylOaO-c4TsRRrxYongPoRkD5BRXdAEUNfNBcO0CYA-6fEinoDZLWdI44otJIuLC1r1rd1OO4ZJuNBBJPKXIEAxhkmml7k0QJRQRfmXu1NGdbfkoENBECSNNdPFN_02je4Lb4HyJiFiwDHPNbQwLf6wf2oLb4HsdedQfEgaox51T61EF2cNpVa3x6dxKAVH3DRW6NG6DGhUHROY4yBzyJOxriR79QhEOuN2kgpts0htebkdEQAr_9oK9jjTCpyqTaUgZu2lKeCYDEt_5AuGSroStGvejmtVJ7Yg"

OUTPUT_CSV = "calyx_projects.csv"
SLEEP_SECONDS = 0.15
PAGE_SIZE = 20  # from your response

# accept both 200 and 201
OK_STATUSES = (200, 201)


def get(d, *keys, default=""):
    cur = d
    for k in keys:
        if cur is None:
            return default
        if isinstance(cur, dict):
            cur = cur.get(k)
        else:
            return default
    return cur if cur is not None else default


def fetch_page(session: requests.Session, page: int):
    headers = {
        "accept": "application/json, text/plain, */*",
        "content-type": "application/json",
        "origin": "https://app.calyxglobal.com",
        "referer": "https://app.calyxglobal.com/",
        "authorization": AUTH_TOKEN,
        "user-agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
    }

    payload = {
        "page": page,
        "page_size": PAGE_SIZE,
        "filters": {}
    }

    resp = session.post(BASE_URL, headers=headers, json=payload, timeout=35)

    if resp.status_code not in OK_STATUSES:
        print(f"[WARN] page {page} → HTTP {resp.status_code}: {resp.text[:200]}")
        return None

    try:
        return resp.json()
    except Exception as e:
        print(f"[WARN] page {page} → could not parse JSON: {e}")
        return None


def main():
    session = requests.Session()

    first = fetch_page(session, 1)
    if not first:
        print("❌ could not fetch page 1")
        return

    projects_root = first.get("projects") or {}
    total_pages = projects_root.get("total_pages", 1)
    total_projects = projects_root.get("total_projects", 0)
    print(f"📦 total projects: {total_projects}, total pages: {total_pages}")

    fieldnames = [
        "registry_project_id",
        "project_id",
        "entry_id",
        "project_unique_id",
        "project_name",
        "parent_project_name",
        "parent_project_id",
        "registry",
        "registry_name",
        "project_workflow_state",
        "is_freemium",
        "is_data_visible",
        "is_live",
        "first_live_date",
        "project_type",
        "project_type_display",
        "project_category",
        "project_category_display",
        "country",
        "country_display",
        "state",
        "state_display",
        "region",
        "region_display",
        "duration_start_year",
        "duration_end_year",
        "duration",
        "ghg_rating",
        "ghg_rating_value",
        "ghg_rating_updated_date",
        "additionality_score",
        "overlapping_claims_score",
        "permanence",
        "overcrediting_score",
        "sdg_impact_rating",
        "sdg_impact_rating_value",
        "sdg_rating_updated_date",
        "sdg_certificate",
        "total_inventory",
        "min_price",
        "max_price",
        "price_range",
        "permissions",
        "methodology",
        "methodology_flat",
        "proponent_name",
        "proponent_display_name",
        "attr_ccp_eligible",
        "attr_corsia_pilot_phase",
        "attr_corsia_first_phase_pending",
        "attr_rightsizing",
        "project_attributes_raw",
        "esr_max_risk_level",
        "esr_max_risk_level_value",
        "esr_areas_json",
        "confirmed_sdg",
        "insufficient_evidence_sdg",
        "rated_under_another_sdg",
        "notify_rating_review",
        "notify_status_update",
        "notify_esr_risk",
    ]

    with open(OUTPUT_CSV, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for page in range(1, total_pages + 1):
            if page == 1:
                page_data = first
            else:
                page_data = fetch_page(session, page)
                if not page_data:
                    print(f"❌ skip page {page}")
                    continue

            proj_root = page_data.get("projects") or {}
            data_list = proj_root.get("data") or []

            print(f"[{page}/{total_pages}] got {len(data_list)} projects")

            for p in data_list:
                attrs = p.get("project_attribute") or []
                attr_names = {a.get("name") for a in attrs if a.get("name")}
                row = {
                    "registry_project_id": p.get("registry_project_id") or "",
                    "project_id": p.get("project_id") or "",
                    "entry_id": p.get("entry_id") or "",
                    "project_unique_id": p.get("project_unique_id") or "",
                    "project_name": p.get("project_name") or "",
                    "parent_project_name": p.get("parent_project_name") or "",
                    "parent_project_id": p.get("parent_project_id") or "",
                    "registry": p.get("registry") or "",
                    "registry_name": p.get("registry_name") or "",
                    "project_workflow_state": p.get("project_workflow_state") or "",
                    "is_freemium": p.get("is_freemium"),
                    "is_data_visible": p.get("is_data_visible"),
                    "is_live": p.get("is_live"),
                    "first_live_date": p.get("first_live_date") or "",
                    "project_type": get(p, "project_type", "name"),
                    "project_type_display": get(p, "project_type", "display_name"),
                    "project_category": get(p, "project_category", "name"),
                    "project_category_display": get(p, "project_category", "display_name"),
                    "country": get(p, "country", "name"),
                    "country_display": get(p, "country", "display_name"),
                    "state": get(p, "state", "name"),
                    "state_display": get(p, "state", "display_name"),
                    "region": get(p, "region", "name"),
                    "region_display": get(p, "region", "display_name"),
                    "duration_start_year": p.get("duration_start_year") or "",
                    "duration_end_year": p.get("duration_end_year") or "",
                    "duration": p.get("duration") or "",
                    "ghg_rating": p.get("ghg_rating") or "",
                    "ghg_rating_value": p.get("ghg_rating_value") or "",
                    "ghg_rating_updated_date": p.get("ghg_rating_updated_date") or "",
                    "additionality_score": p.get("additionality") or "",
                    "overlapping_claims_score": p.get("overlapping_claims") or "",
                    "permanence": p.get("permanence") or "",
                    "overcrediting_score": p.get("overcrediting") or "",
                    "sdg_impact_rating": p.get("sdg_impact_rating") or "",
                    "sdg_impact_rating_value": p.get("sdg_impact_rating_value") or "",
                    "sdg_rating_updated_date": p.get("sdg_rating_updated_date") or "",
                    "sdg_certificate": p.get("sdg_certificate") or "",
                    "total_inventory": p.get("total_inventory") or "",
                    "min_price": p.get("min_price") or "",
                    "max_price": p.get("max_price") or "",
                    "price_range": p.get("price_range") or "",
                    "permissions": ",".join(p.get("permissions") or []),
                    "methodology": ",".join([m.get("display_name", "") for m in (p.get("methodology") or [])]),
                    "methodology_flat": ",".join(p.get("methodology_flat") or []),
                    "proponent_name": get(p, "proponent", "name"),
                    "proponent_display_name": get(p, "proponent", "display_name"),
                    "attr_ccp_eligible": "ccp" in attr_names,
                    "attr_corsia_pilot_phase": "corsia_pilot_phase" in attr_names,
                    "attr_corsia_first_phase_pending": "corsia_first_phase_pending" in attr_names,
                    "attr_rightsizing": "rightsizing" in attr_names,
                    "project_attributes_raw": json.dumps(attrs, ensure_ascii=False),
                    "esr_max_risk_level": get(p, "esr", "esrMaxRiskLevel"),
                    "esr_max_risk_level_value": get(p, "esr", "esrMaxRiskLevelValue"),
                    "esr_areas_json": json.dumps(get(p, "esr", "esrArea", default=[]) or [], ensure_ascii=False),
                    "confirmed_sdg": ",".join([str(s.get("sdg")) for s in (p.get("confirmed_sdg") or []) if s.get("sdg")]),
                    "insufficient_evidence_sdg": ",".join([str(s.get("sdg")) for s in (p.get("insufficient_evidence_sdg") or []) if s.get("sdg")]),
                    "rated_under_another_sdg": ",".join([str(s.get("sdg")) for s in (p.get("rated_under_another_sdg") or []) if s.get("sdg")]),
                    "notify_rating_review": get(p, "notification_flags", "rating_review", default=False),
                    "notify_status_update": get(p, "notification_flags", "status_update", default=False),
                    "notify_esr_risk": get(p, "notification_flags", "esr_risk", default=False),
                }
                writer.writerow(row)

            time.sleep(SLEEP_SECONDS)

    print(f"✅ done → {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
