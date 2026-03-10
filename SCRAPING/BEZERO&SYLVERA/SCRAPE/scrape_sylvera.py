import csv
import json
import time
import requests

BASE_URL = "https://api.sylvera.com/winston/projects"
PAGE_SIZE = 100
SLEEP_SEC = 0.2
SYLVERA_TOKEN = "eyJraWQiOiJzSlFkMHU4bXFTb3k5SWRJbysyRks4UFVvTDdSSlBuZEtWN1BjVVN1V2lVPSIsImFsZyI6IlJTMjU2In0.eyJzdWIiOiI0NzgzNThhMS01ZWNiLTQxNTktYTFlNS00MzRmNjAxZTNjMDMiLCJpc3MiOiJodHRwczpcL1wvY29nbml0by1pZHAuZXUtd2VzdC0xLmFtYXpvbmF3cy5jb21cL2V1LXdlc3QtMV96V00wWXN0YWUiLCJjbGllbnRfaWQiOiIxN2loZjdqamNoNjQ3NWhib244YjhqYWJzMSIsIm9yaWdpbl9qdGkiOiI4NjMwNjJkOC01NDc3LTQyZWEtODk1OC03NGNiOTIxZTc0Y2IiLCJvcmdhbmlzYXRpb25faWQiOiIwMGQyZTMxNS1iZjIxLTQ2ZjMtYWZiMC0zNGFmNjVlMWZmY2QiLCJhdXRoX2FjdG9yX3R5cGUiOiJhcHBfdXNlciIsImV2ZW50X2lkIjoiNTJjYzAyNzQtZDM0MC00YjkxLTg3MTMtNDU4NGY0MzRhOGQ0IiwidXNlcl9pZCI6IjQ3ODM1OGExLTVlY2ItNDE1OS1hMWU1LTQzNGY2MDFlM2MwMyIsInRva2VuX3VzZSI6ImFjY2VzcyIsInNjb3BlIjoiYXdzLmNvZ25pdG8uc2lnbmluLnVzZXIuYWRtaW4gYXBpLWluZ3Jlc3NcL2FsbG93OmFsbCIsImF1dGhfdGltZSI6MTc3MjA4MzUwMSwiZXhwIjoxNzcyMDk2NDE5LCJpYXQiOjE3NzIwOTI4MTksImp0aSI6ImMyNzZmMTVhLTA3NDgtNDU2Ni1hYWRjLTRjYWY4YTI5ZWRmYyIsInVzZXJuYW1lIjoiNDc4MzU4YTEtNWVjYi00MTU5LWExZTUtNDM0ZjYwMWUzYzAzIn0.inoOlG9UJCIQ5-EzGCn8PiZQy4R2nv7UFe7a1OM6kHXGOkmeSV-4LPptTLxbFUC3rfRl5_C7qvxKBKEnHYs2IQNzOORLxWEKISWGUuiZ-_4hCOZpPlpNG2yQ1OqT0idfnskhBmEjwt2JObfcdshVlTrtU8DAxGEZmPimqahNsZ-gBEZr5VSnu23XYBKJZnpBRwwk1j899zg54FOIbz82i6PXtrNgUyplRzoMKtI8ocJbegWrMhHtMbOuGcXI3boI6hAxtr-fkUsko4dc_qe5w09wqZPSHd4dTUxEmjrtFKRB49dMGv1YfbhRChVPiN33n0GtGb4dmyD7RPvH59qXbA"

FILTER = {
    "rating_range": [-1, 7],
    "include_full_ratings": True,
    "include_estimated_ratings": True,
    "include_provisional_ratings": True,
}

ORDER = [
    {"field": "sort_by_rating_type_v2.sort_type", "direction": "asc"},
    {
        "field": "projects_assessment_dates_v2.latest_assessment_date_live",
        "direction": "desc",
    },
]

OUTPUT_JSONL = "sylvera_projects.jsonl"
OUTPUT_CSV = "sylvera_projects.csv"


def build_headers(token: str) -> dict:
    return {
        "accept": "*/*",
        "content-type": "application/json",
        "authorization": f"Bearer {token}",
        "origin": "https://ratings.sylvera.com",
        "referer": "https://ratings.sylvera.com/",
        "x-sylvera-backend": "huxley",
        "user-agent": "Mozilla/5.0",
    }


def build_payload(page: int) -> dict:
    return {
        "limit": PAGE_SIZE,
        "page": page,
        "filter": FILTER,
        "order": ORDER,
    }


def fetch_page(session: requests.Session, page: int) -> dict:
    payload = build_payload(page)
    resp = session.post(BASE_URL, json=payload, timeout=30)
    if resp.status_code == 401:
        raise RuntimeError("Unauthorized (401). Token expired or missing.")
    resp.raise_for_status()
    return resp.json()


def flatten_project(p: dict) -> dict:
    country = p.get("country") or {}
    project_type = p.get("project_type") or {}
    latest = p.get("latest_assessment") or {}
    rating = latest.get("rating") or {}
    rating_range = latest.get("ratingRange") or []
    price = p.get("price_estimate") or {}
    registry = p.get("registry") or {}

    range_min = None
    range_max = None
    for item in rating_range:
        if item.get("range") == "min":
            range_min = item.get("value")
        elif item.get("range") == "max":
            range_max = item.get("value")

    return {
        "id": p.get("id"),
        "sylvera_id": p.get("sylvera_id"),
        "name": p.get("name"),
        "country": country.get("name"),
        "country_iso2": country.get("iso_alpha_2"),
        "project_type": project_type.get("name"),
        "project_type_short": project_type.get("short_name"),
        "status": p.get("status"),
        "offset_type": p.get("offset_type"),
        "is_rated": p.get("is_rated"),
        "estimated_credits_supply": p.get("estimated_credits_supply"),
        "latest_assessment_type": latest.get("type"),
        "latest_assessment_date": latest.get("date"),
        "latest_rating_score": rating.get("score"),
        "latest_rating_type": rating.get("type"),
        "latest_rating_range_min": range_min,
        "latest_rating_range_max": range_max,
        "latest_assessment_source": latest.get("source"),
        "price": price.get("price"),
        "price_vintage": price.get("vintage"),
        "registry_name": registry.get("name"),
        "registry_project_id": registry.get("project_id"),
        "registry_project_url": registry.get("project_url"),
        "accreditations_json": json.dumps(p.get("accreditations") or []),
        "methodologies_json": json.dumps(p.get("methodologies") or []),
        "proponents_json": json.dumps(p.get("proponents") or []),
    }


def main() -> None:
    token = SYLVERA_TOKEN
    if not token or token == "PASTE_YOUR_TOKEN_HERE":
        raise RuntimeError("Set SYLVERA_TOKEN at the top of the file.")

    headers = build_headers(token)

    with requests.Session() as session:
        session.headers.update(headers)

        print("Fetching first page...")
        first = fetch_page(session, 1)
        meta = first.get("meta") or {}
        total = meta.get("total", 0)
        pages = meta.get("pages") or None

        if pages:
            print(f"Total items: {total}")
            print(f"Total pages: {pages}")
        else:
            print("Total pages not provided. Will paginate until empty.")

        fieldnames = []
        if first.get("data"):
            fieldnames = list(flatten_project(first["data"][0]).keys())

        with open(OUTPUT_JSONL, "w", encoding="utf-8") as fjson, open(
            OUTPUT_CSV, "w", newline="", encoding="utf-8"
        ) as fcsv:
            writer = csv.DictWriter(fcsv, fieldnames=fieldnames)
            if fieldnames:
                writer.writeheader()

            def write_page(page_data: dict) -> None:
                for p in page_data.get("data") or []:
                    fjson.write(json.dumps(p) + "\n")
                    if fieldnames:
                        writer.writerow(flatten_project(p))

            write_page(first)

            page = 2
            while True:
                if pages and page > pages:
                    break

                print(f"Fetching page {page}...")
                page_data = fetch_page(session, page)
                data = page_data.get("data") or []
                if not data:
                    break

                write_page(page_data)
                page += 1
                time.sleep(SLEEP_SEC)

    print(f"Done. Wrote {OUTPUT_JSONL} and {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
