"""Exact, deterministic nonpayable presentation; no reward calculations."""

import csv
import hashlib
import html
import io
import json
import os
import tempfile
from dataclasses import dataclass, fields, is_dataclass
from decimal import Decimal
from enum import Enum
from fractions import Fraction
from pathlib import Path

from .rounding import from_smallest_units
from .schema import RewardValidationError, require, validate_precision

FORMATS = ("text", "json", "markdown", "csv")
EVIDENCE_KINDS = (
    "verified_synthetic_test_data",
    "verified_offline_experiment_evidence",
    "provisional_partial_run_evidence",
    "hypothetical_counterfactual_allocations",
    "synthetic_adversarial_scenarios",
    "held_or_unverifiable_evidence",
)


def exact_document(value):
    if type(value) is Fraction:
        return {"numerator": value.numerator, "denominator": value.denominator}
    if type(value) is Decimal:
        require(value.is_finite(), "invalid decimal")
        return str(value)
    if isinstance(value, Enum):
        return value.value
    if is_dataclass(value):
        return {
            f.name: exact_document(getattr(value, f.name))
            for f in fields(value)
            if not (f.name == "budget_binding" and getattr(value, f.name) is None)
        }
    if type(value) in (tuple, list):
        return [exact_document(x) for x in value]
    if type(value) is dict:
        require(all(type(k) is str for k in value), "text report keys required")
        return {k: exact_document(v) for k, v in sorted(value.items())}
    require(
        value is None or type(value) in (str, int, bool),
        "inexact or unsupported report value",
    )
    return value


def canonical(value):
    return json.dumps(
        exact_document(value),
        sort_keys=True,
        ensure_ascii=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def strict_json(path):
    def pairs(items):
        data = {}
        for key, value in items:
            require(key not in data, "duplicate JSON key")
            data[key] = value
        return data

    def invalid(_):
        raise RewardValidationError("inexact JSON numbers are unsupported")

    with local_path(path).open("r", encoding="utf-8-sig") as source:
        return json.load(
            source, object_pairs_hook=pairs, parse_float=invalid, parse_constant=invalid
        )


@dataclass(frozen=True, slots=True)
class ResearchReport:
    """Canonical JSON is immutable; to_dict returns a detached presentation copy."""

    body_json: str

    def __post_init__(self):
        body = json.loads(self.body_json)
        if "budget_provenance" in body:
            from .storage import decode_record

            decode_record(body["budget_provenance"])
        require(canonical(body) == self.body_json, "noncanonical research report")
        require(
            body["schema_version"] == "research_report_v1"
            and body["nonpayable"] is True
            and body["payment_authorized"] is False,
            "nonpayable report required",
        )
        require(body["evidence_kind"] in EVIDENCE_KINDS, "declare evidence kind")
        if body["precision"] is not None:
            validate_precision(Decimal(body["precision"]))

    @property
    def content_sha256(self):
        return hashlib.sha256(self.body_json.encode()).hexdigest()

    def to_dict(self):
        self.__post_init__()
        return {
            **json.loads(self.body_json),
            "result_content_sha256": self.content_sha256,
        }


def make_report(
    report_type,
    result,
    *,
    identity=None,
    snapshot=None,
    adapter=None,
    evidence_kind="held_or_unverifiable_evidence",
    status="provisional",
    included_rounds=(),
    precision=None,
    participant_count=None,
):
    require(evidence_kind in EVIDENCE_KINDS, "unsupported evidence kind")
    body = dict(
        schema_version="research_report_v1",
        report_type=report_type,
        source_result_sha256=getattr(
            result,
            "content_sha256",
            getattr(getattr(result, "report", None), "content_sha256", None),
        ),
        draft_content_sha256=getattr(
            getattr(result, "draft", None), "content_sha256", None
        ),
        draft_confirmation_total_units=getattr(
            getattr(result, "draft", None), "total_allocated_units", None
        ),
        identity=identity,
        adapter_id=getattr(snapshot, "adapter_id", None),
        adapter_version=getattr(adapter, "completion_version", None),
        policy_reference=getattr(snapshot, "policy_sha256", None),
        registry_reference=getattr(snapshot, "registry_sha256", None),
        registered_participant_count=getattr(
            getattr(snapshot, "registry", None), "count", participant_count
        ),
        registered_participant_ids=getattr(
            getattr(snapshot, "registry", None), "ids", None
        ),
        scope=(
            "comparison"
            if report_type in ("compare-policies", "manipulation")
            else identity.scope
            if identity is not None
            else "comparison"
        ),
        source_scope=identity.scope if identity is not None else None,
        precision=(getattr(getattr(snapshot, "policy", None), "precision", precision)),
        unit_definition="integer smallest virtual reward units; not tokens",
        input_evidence_reference=getattr(snapshot, "run_reference", None),
        ledger_snapshot_identity=(
            hashlib.sha256(canonical(snapshot).encode()).hexdigest()
            if snapshot is not None
            else None
        ),
        included_rounds=tuple(included_rounds),
        completeness_status=status,
        evidence_kind=evidence_kind,
        result=result,
        nonpayable=True,
        payment_authorized=False,
        methodology="Calls existing verified reward APIs; formatting does not change calculations.",
        trust_limitations=(
            "Hashes identify content; they are not authentication signatures.",
            "Controller honesty, beneficial ownership and production reviewer authentication remain unverified.",
            "Counterfactual rewards are hypothetical; simulation records never authorize payment.",
            "Reward Gini describes payment inequality; Contribution Gini controls the adaptive split. Neither alone proves fairness.",
            "Rank correlation may be caused by smallest-unit rounding. Descriptive risks are separate from Step 16 experiments.",
            "Negative signed contribution does not prove dishonesty; eligible participants may still receive basic payment without a bonus.",
            "Held, failed or partial sources cannot be described as settlement-ready. No wallet binding or transaction execution exists.",
        ),
    )
    budget = getattr(snapshot, "budget_binding", None)
    if budget is not None:
        from .storage import canonical_record

        budget.__post_init__()
        body["budget_provenance"] = canonical_record(budget)
    return ResearchReport(canonical(body))


def _walk(value, path="result"):
    if isinstance(value, dict):
        yield path, value
        for key, item in value.items():
            yield from _walk(item, path + "/" + key)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from _walk(item, path + "/" + str(index))


def tabular_rows(report, table="participants"):
    require(table in ("participants", "rounds"), "unsupported CSV table")
    body = report.to_dict()
    rows = []
    for path, value in _walk(body["result"]):
        node, policy, round_id = body["result"], None, None
        for part in path.split("/")[1:]:
            if isinstance(node, dict):
                policy = node.get("policy_id", policy)
                request = (
                    node.get("request") if isinstance(node.get("request"), dict) else {}
                )
                round_id = node.get("round_id", request.get("round_id", round_id))
                node = node[part]
            else:
                node = node[int(part)]
        if isinstance(node, dict):
            policy = node.get("policy_id", policy)
            request = (
                node.get("request") if isinstance(node.get("request"), dict) else {}
            )
            round_id = node.get("round_id", request.get("round_id", round_id))
        if (
            table == "participants"
            and "participant_id" in value
            and any(k in value for k in ("basic_units", "bonus_units", "total_units"))
        ):
            keys = (
                "participant_id",
                "basic_units",
                "bonus_units",
                "total_units",
                "signed_value",
                "bonus_score",
                "basic_eligible",
                "bonus_eligible",
            )
        elif table == "rounds" and (
            "round_id" in value
            and any(
                k in value
                for k in (
                    "budget_units",
                    "total_budget_units",
                    "retained_units",
                    "method",
                )
            )
            or isinstance(value.get("request"), dict)
            and "round_id" in value["request"]
            and "budget_units" in value
        ):
            keys = (
                "round_id",
                "budget_units",
                "total_budget_units",
                "allocated_units",
                "retained_units",
                "method",
                "status",
            )
        else:
            continue
        metrics = {}
        if table == "rounds":
            reward = value.get("all_registered") or {}
            eligible_reward = value.get("eligible_only") or {}
            contribution = value.get("contribution_gini") or {}
            alignment = value.get("alignment") or {}
            rank = alignment.get("signed_vs_total") or {}
            metrics = dict(
                standard_reward_gini=reward.get("standard"),
                normalized_reward_gini=reward.get("normalized"),
                reward_gini_availability=reward.get(
                    "availability", "unavailable_in_this_row"
                ),
                eligible_standard_reward_gini=eligible_reward.get("standard"),
                eligible_normalized_reward_gini=eligible_reward.get("normalized"),
                eligible_reward_gini_availability=eligible_reward.get(
                    "availability", "unavailable_in_this_row"
                ),
                standard_contribution_gini=contribution.get("standard"),
                normalized_contribution_gini=contribution.get("normalized"),
                contribution_gini_availability=contribution.get(
                    "reason", "unavailable_or_not_applicable"
                ),
                signed_reward_spearman=rank.get("spearman"),
                alignment_availability=rank.get(
                    "availability",
                    alignment.get("availability", "unavailable_in_this_row"),
                ),
            )
        rows.append(
            {
                "context": path,
                "policy_id": policy,
                "comparison_view": "primary"
                if "/primary/" in path
                else "secondary"
                if "/secondary/" in path
                else None,
                "source_round_id": round_id,
                **{k: value.get(k) for k in keys},
                **(
                    {
                        "round_id": value.get(
                            "round_id", value.get("request", {}).get("round_id")
                        )
                    }
                    if table == "rounds"
                    else {}
                ),
                **metrics,
                "precision": body["precision"],
                "scope": body["scope"],
                "evidence_kind": body["evidence_kind"],
                "semantic_report_sha256": report.content_sha256,
            }
        )
    return tuple(
        sorted(
            rows,
            key=lambda r: (
                str(r.get("participant_id", "")),
                r.get("round_id", r.get("source_round_id"))
                if type(r.get("round_id", r.get("source_round_id"))) is int
                else -1,
                r["context"],
            ),
        )
    )


def _cell(value):
    if value is None:
        return "unavailable"
    if type(value) in (dict, list):
        return canonical(value)
    return str(value)


def csv_safe(value):
    value = _cell(value)
    # Leading whitespace/control characters can hide a spreadsheet formula.
    if value.lstrip().startswith(("=", "+", "-", "@")) or (
        value and ord(value[0]) < 32
    ):
        value = "'" + value
    return value


def _markdown(value):
    value = html.escape(str(value), quote=True)
    for c in ("\\", "`", "*", "_", "[", "]", "|", "#"):
        value = value.replace(c, "\\" + c)
    return value.replace("\r", " ").replace("\n", "<br>")


def _terminal(value):
    return "".join(
        f"\\u{ord(c):04x}" if ord(c) < 32 or ord(c) == 127 else c for c in str(value)
    )


def _money(value, precision):
    if type(value) is not int or precision is None:
        return "unavailable"
    return (
        "-" if value < 0 else ""
    ) + f"{from_smallest_units(abs(value), Decimal(precision)):f}"


def render(report, format="text", *, table="participants"):
    require(format in FORMATS, "unsupported output format")
    body = report.to_dict()
    if format == "json":
        return json.dumps(body, sort_keys=True, ensure_ascii=True, indent=2) + "\n"
    if format == "csv":
        rows = tabular_rows(report, table)
        stream = io.StringIO(newline="")
        columns = (
            tuple(rows[0])
            if rows
            else ("context", "availability", "semantic_report_sha256")
        )
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: csv_safe(v) for k, v in row.items()})
        if not rows:
            writer.writerow(
                dict(
                    context=table,
                    availability="unavailable: no suitable table; use JSON for nested results",
                    semantic_report_sha256=report.content_sha256,
                )
            )
        return stream.getvalue()
    escape = _markdown if format == "markdown" else _terminal
    lines = [
        "# FEDERATED LEARNING REWARD REPORT"
        if format == "markdown"
        else "FEDERATED LEARNING REWARD REPORT"
    ]
    for key in (
        "report_type",
        "identity",
        "completeness_status",
        "evidence_kind",
        "scope",
        "registered_participant_count",
        "registered_participant_ids",
        "precision",
        "unit_definition",
        "result_content_sha256",
        "draft_content_sha256",
        "draft_confirmation_total_units",
    ):
        lines.append(f"{key.replace('_', ' ').title()}: {escape(_cell(body[key]))}")
    lines += [
        "",
        "Settlement authorization: NONE. Blockchain transfers: NONE.",
        "",
        "Methodology: existing verified APIs; all amounts are virtual and nonpayable.",
        "",
        "Results (unavailable means missing/not applicable, never invented zero):",
    ]
    if body["completeness_status"] not in (
        "verified_current_nonpayable",
        "synthetic_nonpayable",
    ):
        lines.append(
            "Training completion or reward evidence is incomplete. Available totals are provisional and cannot approve a settlement draft."
        )
    if body["report_type"] == "fairness":
        lines.append(
            "Read the five areas separately: Reward Gini, contribution-reward alignment, equal treatment, reward stability, and descriptive manipulation indicators. Lower inequality alone is not a fairness verdict."
        )
    if body["report_type"] == "compare-policies":
        lines.append(
            "Primary compares Round 2 onward. Secondary includes the same Round 1 for every policy. Alternatives are hypothetical; saved adaptive rewards remain unchanged."
        )
    if body["draft_content_sha256"] is not None:
        lines.append(
            "For an explicit offline review, confirm the draft content SHA-256 and exact smallest-unit total shown above. The report-content hash is a different identity; neither authorizes payment."
        )
    lines.append(
        "JSON retains complete exact source records. This human view omits repeated source games, request objects and confusion tables."
    )

    # Render all recorded scalar fields and exact fractions, retaining contextual
    # paths so primary/secondary views and metric populations never get conflated.
    def describe(value, path="result"):
        if isinstance(value, dict):
            if set(value) == {"numerator", "denominator"}:
                lines.append(
                    f"{escape(path)}: {value['numerator']}/{value['denominator']}"
                )
            else:
                for k, v in value.items():
                    if k in (
                        "source_utilities",
                        "source_attribution",
                        "request",
                        "confusion_counts",
                        "utilities",
                    ):
                        lines.append(
                            f"{escape(path + '/' + k)}: full exact source details retained in JSON"
                        )
                        continue
                    describe(v, path + "/" + k)
        elif isinstance(value, list):
            if not value:
                lines.append(f"{escape(path)}: none recorded")
            for i, item in enumerate(value):
                describe(item, path + "/" + str(i))
        else:
            lines.append(f"{escape(path)}: {escape(_cell(value))}")

    rows = tabular_rows(report)
    for path, value in _walk(body["result"]):
        if all(
            key in value
            for key in (
                "total_budget_units",
                "total_allocated_units",
                "total_retained_units",
            )
        ):
            lines.append(
                f"{escape(path)} — included budget: {_money(value['total_budget_units'], body['precision'])}; allocated: {_money(value['total_allocated_units'], body['precision'])}; retained separately: {_money(value['total_retained_units'], body['precision'])} reward units."
            )
    if rows:
        lines += [
            "",
            "Participant | Basic (smallest units) | Bonus (smallest units) | Total (smallest units) | Context",
            "--- | ---: | ---: | ---: | ---",
        ]
        for row in rows:
            lines.append(
                " | ".join(
                    escape(_cell(row.get(k)))
                    for k in (
                        "participant_id",
                        "basic_units",
                        "bonus_units",
                        "total_units",
                    )
                )
                + " | "
                + escape(row["context"])
            )
        if body["precision"] is not None:
            lines += [
                "",
                "Participant | Basic (reward units) | Bonus (reward units) | Total (reward units)",
                "--- | ---: | ---: | ---:",
            ]
            for row in rows:
                amounts = [
                    f"{from_smallest_units(row[k], Decimal(body['precision'])):f}"
                    if type(row.get(k)) is int and row[k] >= 0
                    else "unavailable"
                    for k in ("basic_units", "bonus_units", "total_units")
                ]
                lines.append(" | ".join([escape(row["participant_id"]), *amounts]))
    economic_rows = tuple(
        value
        for _, value in _walk(body["result"])
        if all(
            k in value
            for k in (
                "policy_id",
                "attacker_before_units",
                "attacker_after_units",
                "absolute_gain_units",
            )
        )
    )
    if economic_rows:
        lines += [
            "",
            "Synthetic economic findings (declared game assumptions; not proof of real attacks):",
            "Policy | Attacker before (reward units) | Attacker after (reward units) | Gain (reward units)",
            "--- | ---: | ---: | ---:",
        ]
        for row in economic_rows:
            lines.append(
                " | ".join(
                    [
                        escape(row["policy_id"]),
                        *(
                            _money(row[k], body["precision"])
                            for k in (
                                "attacker_before_units",
                                "attacker_after_units",
                                "absolute_gain_units",
                            )
                        ),
                    ]
                )
            )
    describe(body["result"])
    lines += ["", "Safety and trust boundaries:"] + [
        escape(x) for x in body["trust_limitations"]
    ]
    return "\n".join(lines) + "\n"


class UnsafeExport(RewardValidationError):
    pass


def local_path(value):
    path = Path(value)
    require(
        not str(value).startswith(("\\\\", "//"))
        and not path.drive.startswith("\\\\")
        and "://" not in str(value),
        "offline commands require local filesystem paths",
    )
    return path


def _below(path, parent):
    return path == parent or parent in path.parents


def _reparse(path):
    """Reject Windows reparse points, including junctions on Python 3.11."""
    try:
        return path.is_symlink() or bool(
            getattr(os.lstat(path), "st_file_attributes", 0) & 0x400
        )
    except FileNotFoundError:
        return False


def export_report(
    report, destination, *, format="json", table="participants", protected_paths=()
):
    """New files only; no overwrite mode, explicit existing parent, atomic link.

    Directory symlinks/junctions are refused. An atomic hard-link installs the
    completed temporary file without replacing a concurrently created target.
    """
    try:
        raw = local_path(destination)
    except RewardValidationError as exc:
        raise UnsafeExport("offline exports require local paths") from exc
    if (
        ".." in raw.parts
        or not raw.name
        or ":" in raw.name
        or any(ord(c) < 32 for c in raw.name)
        or raw.suffix.lower() not in {".json", ".md", ".txt", ".csv"}
    ):
        raise UnsafeExport("unsafe report filename or traversal")
    expected = {"json": ".json", "markdown": ".md", "text": ".txt", "csv": ".csv"}
    if format not in expected or raw.suffix.lower() != expected[format]:
        raise UnsafeExport("report extension must match output format")
    absolute = raw.absolute()
    for part in (absolute, *absolute.parents):
        if _reparse(part):
            raise UnsafeExport("symlink/junction report destinations are not allowed")
    resolved = absolute.resolve()
    project = Path(__file__).resolve().parents[2]
    protected = tuple(Path(p).resolve() for p in protected_paths) + tuple(
        project / p
        for p in (
            "artifacts",
            "src",
            "tests",
            "reward_configs",
            "data",
            ".venv",
            ".git",
        )
    )
    if any(_below(resolved, p) for p in protected) or resolved.exists():
        raise UnsafeExport("existing or protected output destination")
    if not resolved.parent.is_dir():
        raise UnsafeExport("report parent directory must already exist")
    payload = render(report, format, table=table).encode("utf-8")
    temporary = None
    try:
        fd, temporary = tempfile.mkstemp(prefix=".reward_report_", dir=resolved.parent)
        with os.fdopen(fd, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        # Check again after writing, before publishing.
        if resolved.parent.resolve() != absolute.parent.resolve() or any(
            _reparse(p) for p in absolute.parents
        ):
            raise UnsafeExport("destination changed during export")
        try:
            os.link(temporary, resolved)
        except FileExistsError as exc:
            raise UnsafeExport(
                "output appeared during export; never overwrite"
            ) from exc
    except PermissionError as exc:
        raise UnsafeExport("report destination is not writable") from exc
    finally:
        if temporary is not None:
            Path(temporary).unlink(missing_ok=True)
    return resolved
