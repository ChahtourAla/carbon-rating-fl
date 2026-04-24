from __future__ import annotations

import json
import re
import unicodedata

import pandas as pd

MISSING_TOKEN = "missing"


COUNTRY_TO_ISO3 = {
    "albania": "ALB",
    "algeria": "DZA",
    "angola": "AGO",
    "argentina": "ARG",
    "armenia": "ARM",
    "australia": "AUS",
    "austria": "AUT",
    "azerbaijan": "AZE",
    "bahamas": "BHS",
    "bahrain": "BHR",
    "bangladesh": "BGD",
    "belize": "BLZ",
    "benin": "BEN",
    "bolivia": "BOL",
    "bosnia and herzegovina": "BIH",
    "botswana": "BWA",
    "brazil": "BRA",
    "bulgaria": "BGR",
    "burkina faso": "BFA",
    "burundi": "BDI",
    "cabo verde": "CPV",
    "cambodia": "KHM",
    "cameroon": "CMR",
    "canada": "CAN",
    "central african republic": "CAF",
    "chad": "TCD",
    "chile": "CHL",
    "china": "CHN",
    "colombia": "COL",
    "comoros": "COM",
    "congo": "COG",
    "costa rica": "CRI",
    "cote d'ivoire": "CIV",
    "cote divoire": "CIV",
    "cuba": "CUB",
    "cyprus": "CYP",
    "democratic people's republic of korea": "PRK",
    "democratic peoples republic of korea": "PRK",
    "democratic republic of congo": "COD",
    "denmark": "DNK",
    "djibouti": "DJI",
    "dominican republic": "DOM",
    "ecuador": "ECU",
    "egypt": "EGY",
    "el salvador": "SLV",
    "equatorial new guinea": "GNQ",
    "eritrea": "ERI",
    "estonia": "EST",
    "ethiopia": "ETH",
    "fiji": "FJI",
    "france": "FRA",
    "gabon": "GAB",
    "gambia": "GMB",
    "georgia": "GEO",
    "germany": "DEU",
    "ghana": "GHA",
    "greece": "GRC",
    "guatemala": "GTM",
    "guinea": "GIN",
    "guinea-bissau": "GNB",
    "guyana": "GUY",
    "haiti": "HTI",
    "honduras": "HND",
    "hong kong s.a.r.": "HKG",
    "hong kong sar": "HKG",
    "hungary": "HUN",
    "iceland": "ISL",
    "india": "IND",
    "indonesia": "IDN",
    "iran": "IRN",
    "iraq": "IRQ",
    "ireland": "IRL",
    "israel": "ISR",
    "italy": "ITA",
    "jamaica": "JAM",
    "japan": "JPN",
    "jordan": "JOR",
    "kazakhstan": "KAZ",
    "kenya": "KEN",
    "kuwait": "KWT",
    "lao people's democratic republic": "LAO",
    "lao peoples democratic republic": "LAO",
    "latvia": "LVA",
    "lebanon": "LBN",
    "lesotho": "LSO",
    "liberia": "LBR",
    "libya": "LBY",
    "lithuania": "LTU",
    "madagascar": "MDG",
    "malawi": "MWI",
    "malaysia": "MYS",
    "mali": "MLI",
    "mauritania": "MRT",
    "mauritius": "MUS",
    "mexico": "MEX",
    "moldova": "MDA",
    "mongolia": "MNG",
    "montenegro": "MNE",
    "morocco": "MAR",
    "mozambique": "MOZ",
    "myanmar": "MMR",
    "namibia": "NAM",
    "nepal": "NPL",
    "netherlands": "NLD",
    "new zealand": "NZL",
    "nicaragua": "NIC",
    "niger": "NER",
    "nigeria": "NGA",
    "oman": "OMN",
    "pakistan": "PAK",
    "panama": "PAN",
    "papua new guinea": "PNG",
    "paraguay": "PRY",
    "peru": "PER",
    "philippines": "PHL",
    "poland": "POL",
    "portugal": "PRT",
    "qatar": "QAT",
    "republic of korea": "KOR",
    "romania": "ROU",
    "russian federation": "RUS",
    "rwanda": "RWA",
    "saudi arabia": "SAU",
    "senegal": "SEN",
    "serbia": "SRB",
    "sierra leone": "SLE",
    "singapore": "SGP",
    "somalia": "SOM",
    "south africa": "ZAF",
    "spain": "ESP",
    "sri lanka": "LKA",
    "sudan": "SDN",
    "suriname": "SUR",
    "sweden": "SWE",
    "switzerland": "CHE",
    "syria": "SYR",
    "taiwan": "TWN",
    "tajikistan": "TJK",
    "thailand": "THA",
    "the former yugoslav republic of macedonia": "MKD",
    "timor-leste": "TLS",
    "togo": "TGO",
    "tunisia": "TUN",
    "turkey": "TUR",
    "turkmenistan": "TKM",
    "uganda": "UGA",
    "ukraine": "UKR",
    "united arab emirates": "ARE",
    "united kingdom": "GBR",
    "united republic of tanzania": "TZA",
    "united states of america": "USA",
    "uruguay": "URY",
    "uzbekistan": "UZB",
    "viet nam": "VNM",
    "zambia": "ZMB",
    "zimbabwe": "ZWE",
}


REGISTRY_DISPLAY_ALIASES = {
    "verra": "Verra",
    "verified carbon standard": "VCS",
    "vcs": "VCS",
    "gold standard": "Gold Standard",
    "gs": "GS",
    "american carbon registry": "American Carbon Registry",
    "acr": "American Carbon Registry",
    "climate action reserve": "Climate Action Reserve",
    "car": "Climate Action Reserve",
    "clean development mechanism": "CDM Registry",
    "cdm": "CDM Registry",
    "cdm registry": "CDM Registry",
    "puro": "Puro.Earth",
    "puro earth": "Puro.Earth",
    "puro.earth": "Puro.Earth",
    "biocarbon standard": "BioCarbon Standard",
    "cercarbono": "Cercarbono",
    "global carbon council": "Global Carbon Council",
    "carbon assets tracking system (cats)": "Carbon Assets Tracking System (CATS)",
    "thailand carbon credit registry": "Thailand Carbon Credit Registry",
    "asia carbon institute": "Asia Carbon Institute",
}


REGISTRY_FAMILY_ALIASES = {
    "verra": "verra",
    "verified carbon standard": "verra",
    "vcs": "verra",
    "gold standard": "gold_standard",
    "gs": "gold_standard",
    "american carbon registry": "acr",
    "acr": "acr",
    "climate action reserve": "car",
    "car": "car",
    "clean development mechanism": "cdm",
    "cdm": "cdm",
    "cdm registry": "cdm",
    "puro": "puro",
    "puro earth": "puro",
    "puro.earth": "puro",
    "biocarbon standard": "biocarbon_standard",
    "cercarbono": "cercarbono",
    "global carbon council": "global_carbon_council",
    "carbon assets tracking system (cats)": "cats",
    "thailand carbon credit registry": "thailand_carbon_credit_registry",
    "asia carbon institute": "asia_carbon_institute",
}


def normalize_ascii(value: object) -> str:
    if pd.isna(value):
        return ""
    text = str(value).strip()
    if not text or text.lower() == "nan":
        return ""
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")


def normalize_text(value: object) -> str:
    text = normalize_ascii(value).lower()
    if not text:
        return ""
    text = text.replace("&", " and ")
    text = re.sub(r"[\[\]\{\}\(\)\"']", " ", text)
    text = re.sub(r"[_/\\|,+-]+", " ", text)
    text = re.sub(r"[.:]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def json_or_scalar_tokens(value: object) -> list[str]:
    raw = normalize_ascii(value)
    if not raw:
        return []

    if raw.startswith("[") and raw.endswith("]"):
        try:
            parsed = json.loads(raw.replace("'", '"'))
        except Exception:
            parsed = None
        if isinstance(parsed, list):
            return [str(item) for item in parsed if str(item).strip()]

    return [seg.strip() for seg in raw.split(";") if seg.strip()] or [raw]


def dedupe_preserve_order(values: list[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for value in values:
        if value and value not in seen:
            seen.add(value)
            ordered.append(value)
    return ordered


def clean_joined_text(values: list[object]) -> str:
    tokens = [normalize_ascii(value).strip() for value in values if normalize_ascii(value).strip()]
    tokens = dedupe_preserve_order(tokens)
    return ";".join(tokens)


def normalize_registry_display(value: object) -> str:
    cleaned = normalize_text(value)
    if not cleaned:
        return MISSING_TOKEN
    return REGISTRY_DISPLAY_ALIASES.get(cleaned, normalize_ascii(value).strip() or MISSING_TOKEN)


def canonical_registry_family(value: object) -> str:
    cleaned = normalize_text(value)
    if not cleaned:
        return MISSING_TOKEN
    return REGISTRY_FAMILY_ALIASES.get(cleaned, cleaned)


def normalize_registry_project_id(registry_name: object, value: object) -> str:
    family = canonical_registry_family(registry_name)
    text = normalize_ascii(value).strip()
    if not text:
        return ""

    if text.startswith("[") and text.endswith("]"):
        tokens = json_or_scalar_tokens(text)
        text = tokens[0] if tokens else ""

    text = re.sub(r"\.0$", "", text)
    text = re.sub(r"\s+", "", text)
    upper = text.upper()

    if family == "verra":
        upper = re.sub(r"^(VCS|VERRA)", "", upper)
    elif family == "gold_standard":
        upper = re.sub(r"^GS", "", upper)
    elif family == "acr":
        upper = re.sub(r"^ACR", "", upper)
    elif family == "car":
        upper = re.sub(r"^CAR", "", upper)
    elif family == "cdm":
        upper = upper
    elif family == "puro":
        upper = re.sub(r"^PURO", "", upper)

    upper = upper.strip("-_ ")
    return upper or text


def build_project_key(registry_name: object, registry_project_id: object) -> str:
    display = normalize_registry_display(registry_name)
    identifier = normalize_ascii(registry_project_id).strip()
    if not display or display == MISSING_TOKEN or not identifier:
        return ""
    return f"{display}|{identifier}"


def canonical_registry_project_key(registry_name: object, registry_project_id: object) -> str:
    family = canonical_registry_family(registry_name)
    identifier = normalize_registry_project_id(registry_name, registry_project_id)
    if family == MISSING_TOKEN or not identifier:
        return ""
    return f"{family}|{identifier}"


def normalize_project_name(value: object) -> str:
    cleaned = normalize_text(value)
    return cleaned or MISSING_TOKEN


def _country_from_token(token: str) -> str:
    token_ascii = normalize_ascii(token).strip()
    if not token_ascii:
        return MISSING_TOKEN

    upper = re.sub(r"[^A-Z]", "", token_ascii.upper())
    if len(upper) == 3:
        return upper

    cleaned = normalize_text(token_ascii)
    if not cleaned or cleaned == "not specified":
        return MISSING_TOKEN

    return COUNTRY_TO_ISO3.get(cleaned, MISSING_TOKEN)


def normalize_country_to_iso3(value: object) -> str:
    tokens = json_or_scalar_tokens(value)
    if not tokens:
        return MISSING_TOKEN

    for token in tokens:
        country = _country_from_token(token)
        if country != MISSING_TOKEN:
            return country
    return MISSING_TOKEN
