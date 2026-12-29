"""Deterministic, synthetic-only review. No shell, network, database or model."""
from __future__ import annotations

import argparse
import hashlib
from html import escape
import json
import re
import sys
from pathlib import Path
from typing import Any

MAX_BYTES = 256 * 1024
MAX_RECORDS = 100
MAX_STREAM_CHARS = 8_192
KINDS = (
    "audit_service",
    "firewall_status",
    "pending_security_updates",
    "recent_auth_failures",
    "backup_verification",
)
LABELS = {
    "audit_service": "Local audit service",
    "firewall_status": "Local firewall",
    "pending_security_updates": "Pending security updates",
    "recent_auth_failures": "Authentication failure count (15-minute window)",
    "backup_verification": "Backup verification",
}
ROOT_FIELDS = {"schema_version", "synthetic", "case_id", "records"}
RECORD_FIELDS = {
    "evidence_id", "kind", "execution_state", "exit_code",
    "timed_out", "output_truncated", "stdout", "stderr",
}
NOTICES = (
    "Synthetic exercise only. A supplied marker is not independent proof of provenance.",
    "OBSERVED means a valid captured field in this fixture, not independently verified host state.",
    "INFERRED is a deterministic triage suggestion, not a finding of compromise.",
    "UNVERIFIED means unknown: missing, incomplete, inconsistent or unsupported evidence.",
    "Only allowlisted fields and opaque IDs appear in this report; raw streams are never exported.",
    "Triage thresholds are illustrative rules, not calibrated incident-detection metrics.",
    "Digest matches establish fixture integrity against a local manifest, not authenticity.",
    "No retention or erasure is performed. This entry point reads a fixture and writes only to stdout.",
)


class ReviewError(ValueError):
    """An error whose fixed message never contains untrusted input."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ReviewError(message)


def unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for key, value in pairs:
        require(key not in output, "Duplicate JSON key.")
        output[key] = value
    return output


def invalid_constant(_: str) -> None:
    raise ReviewError("Non-finite JSON constant.")


def decode_json(raw: bytes) -> Any:
    require(len(raw) <= MAX_BYTES, "Input exceeds size limit.")
    try:
        payload = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=unique_object,
            parse_constant=invalid_constant,
        )
    except ReviewError:
        raise
    except (UnicodeError, ValueError, RecursionError):
        raise ReviewError("Invalid input encoding or JSON.") from None
    return payload


def decode_fixture(raw: bytes) -> dict[str, Any]:
    return validate_fixture(decode_json(raw))


def validate_fixture(payload: Any) -> dict[str, Any]:
    require(type(payload) is dict and set(payload) == ROOT_FIELDS,
            "Unexpected fixture schema.")
    require(type(payload["schema_version"]) is int and payload["schema_version"] == 1,
            "Unsupported fixture schema version.")
    require(payload["synthetic"] is True, "Only declared synthetic fixtures are accepted.")
    case = payload["case_id"]
    require(type(case) is str and re.fullmatch(r"CASE-[0-9]{4}", case) is not None,
            "Invalid synthetic case ID.")
    records = payload["records"]
    require(type(records) is list and len(records) <= MAX_RECORDS,
            "Invalid record count.")
    ids: set[str] = set()
    for record in records:
        require(type(record) is dict and set(record) == RECORD_FIELDS,
                "Unexpected evidence record schema.")
        evidence_id = record["evidence_id"]
        require(type(evidence_id) is str and re.fullmatch(r"E-[0-9]{4}", evidence_id) is not None,
                "Invalid synthetic evidence ID.")
        require(evidence_id not in ids, "Duplicate evidence ID.")
        ids.add(evidence_id)
        require(type(record["kind"]) is str and record["kind"] in KINDS,
                "Unrecognized evidence category.")
        require(type(record["execution_state"]) is str and record["execution_state"] in
                {"completed", "failed", "interrupted", "not_captured"},
                "Invalid capture state.")
        code = record["exit_code"]
        require(code is None or (type(code) is int and 0 <= code <= 255),
                "Invalid exit status.")
        require(type(record["timed_out"]) is bool and type(record["output_truncated"]) is bool,
                "Invalid capture flags.")
        require(all(type(record[key]) is str and len(record[key]) <= MAX_STREAM_CHARS
                    for key in ("stdout", "stderr")), "Invalid captured stream.")
    return payload


def local_bytes(root: Path, name: str) -> bytes:
    candidate = root / name
    try:
        require(root.resolve(strict=True) == root and candidate.resolve(strict=True) == candidate,
                "Fixture symlinks are not accepted.")
        require(candidate.is_file(), "Fixture must be a regular file.")
        with candidate.open("rb") as source:
            raw = source.read(MAX_BYTES + 1)
    except (OSError, RuntimeError):
        raise ReviewError("Fixture or manifest unavailable.") from None
    require(len(raw) <= MAX_BYTES, "Input exceeds size limit.")
    return raw


def fixture_manifest(raw: bytes) -> dict[str, str]:
    document = decode_json(raw)
    require(type(document) is dict and set(document) == {"manifest_version", "fixtures"},
            "Unexpected digest manifest schema.")
    require(type(document["manifest_version"]) is int and document["manifest_version"] == 1,
            "Unsupported digest manifest version.")
    entries = document["fixtures"]
    require(type(entries) is dict and 1 <= len(entries) <= MAX_RECORDS,
            "Invalid digest manifest entry count.")
    require(all(type(key) is str and re.fullmatch(r"case-[0-9]{4}\.json", key) is not None
                and type(value) is str and re.fullmatch(r"[0-9a-f]{64}", value) is not None
                for key, value in entries.items()), "Invalid digest manifest entry.")
    return entries


def check_fixture_digest(raw: bytes, expected: str) -> str:
    require(type(expected) is str and re.fullmatch(r"[0-9a-f]{64}", expected) is not None,
            "Invalid expected fixture digest.")
    actual = hashlib.sha256(raw).hexdigest()
    require(actual == expected, "Fixture bytes do not match the recorded manifest digest.")
    return actual


def verified_fixture(name: str) -> tuple[dict[str, Any], dict[str, str]]:
    """Read only a local synthetic fixture with a matching recorded SHA-256."""
    require(re.fullmatch(r"case-[0-9]{4}\.json", name) is not None,
            "Fixture must be named case-NNNN.json inside the local fixtures folder.")
    root = Path(__file__).resolve().parent / "fixtures"
    manifest_raw = local_bytes(root, "manifest.json")
    manifest = fixture_manifest(manifest_raw)
    require(name in manifest, "Fixture has no recorded manifest digest.")
    raw = local_bytes(root, name)
    digest = check_fixture_digest(raw, manifest[name])
    payload = decode_fixture(raw)
    require(payload["case_id"] == name.removesuffix(".json").upper(),
            "Fixture filename and case ID differ.")
    return payload, {
        "integrity": "MATCHES_LOCAL_MANIFEST",
        "fixture_file": name,
        "fixture_sha256": digest,
        "manifest_sha256": hashlib.sha256(manifest_raw).hexdigest(),
        "authenticity": "NOT_ESTABLISHED",
    }


def read_fixture(name: str) -> dict[str, Any]:
    return verified_fixture(name)[0]


def captured_value(record: dict[str, Any]) -> str | int | None:
    """Parse tiny allowlisted synthetic collector formats; never copy raw output."""
    if (record["execution_state"] != "completed" or record["exit_code"] != 0
            or record["timed_out"] or record["output_truncated"]):
        return None
    value = record["stdout"].strip()
    kind = record["kind"]
    if kind == "audit_service":
        return value if value in {"active", "inactive", "failed"} else None
    if kind == "firewall_status":
        return value if value in {"enabled", "disabled"} else None
    if kind == "backup_verification":
        return value if value in {"passed", "failed"} else None
    if kind == "pending_security_updates":
        match = re.fullmatch(r"security_updates_pending=([0-9]{1,5})", value)
    else:
        match = re.fullmatch(r"failed_signins=([0-9]{1,5}); window_minutes=15", value)
    return int(match[1]) if match else None


def check_kind(kind: str, records: list[dict[str, Any]]) -> dict[str, Any]:
    matched = sorted(
        (record for record in records if record["kind"] == kind),
        key=lambda record: record["evidence_id"],
    )
    result: dict[str, Any] = {
        "claim_id": f"C-{KINDS.index(kind) + 1:02d}",
        "check": kind,
        "label": LABELS[kind],
        "state": "UNVERIFIED",
        "evidence_ids": [record["evidence_id"] for record in matched],
        "value": None,
    }
    if not matched:
        result["finding"] = "Unknown: no matching evidence record was supplied."
        return result
    values = [captured_value(record) for record in matched]
    if any(value is None for value in values):
        result["finding"] = (
            "Unknown: at least one matching record is incomplete or has unsupported output."
        )
        return result
    if len(set(values)) != 1:
        result["finding"] = "Unknown: matching records disagree; no authoritative value established."
        return result
    result.update(state="OBSERVED", value=values[0], finding="Valid field in synthetic capture.")
    return result


def review(payload: Any) -> dict[str, Any]:
    payload = validate_fixture(payload)
    checks = [check_kind(kind, payload["records"]) for kind in KINDS]
    concern = {
        "audit_service": lambda value: value != "active",
        "firewall_status": lambda value: value == "disabled",
        "pending_security_updates": lambda value: value > 0,
        "recent_auth_failures": lambda value: value >= 5,
        "backup_verification": lambda value: value == "failed",
    }
    observed = [item for item in checks if item["state"] == "OBSERVED"]
    flagged = [item for item in observed if concern[item["check"]](item["value"])]
    if flagged:
        priority = {
            "state": "INFERRED",
            "evidence_ids": sorted({eid for item in flagged for eid in item["evidence_ids"]}),
            "finding": "Review the flagged controls first; a finding of compromise is not established.",
            "related_claim_ids": [item["claim_id"] for item in flagged],
        }
    elif len(observed) == len(checks):
        priority = {
            "state": "INFERRED",
            "evidence_ids": sorted({eid for item in observed for eid in item["evidence_ids"]}),
            "finding": "No triage flag in these limited fields; this is not a clean bill of health.",
            "related_claim_ids": [item["claim_id"] for item in observed],
        }
    else:
        priority = {
            "state": "UNVERIFIED",
            "evidence_ids": sorted({eid for item in checks for eid in item["evidence_ids"]}),
            "finding": "Unknown: no observed triage flag, but evidence coverage is incomplete.",
            "related_claim_ids": [item["claim_id"] for item in checks],
        }
    return {
        "report_version": 1,
        "case_id": payload["case_id"],
        "data_class": "synthetic",
        "input_records": len(payload["records"]),
        "coverage": {"observed": len(observed), "unverified": len(checks) - len(observed),
                     "total_checks": len(checks)},
        "checks": checks,
        "assessment": [
            {"claim_id": "A-01", "label": "Triage suggestion", **priority},
            {
                "claim_id": "A-02", "label": "Compromise or containment",
                "state": "UNVERIFIED", "evidence_ids": [], "related_claim_ids": [],
                "finding": "Unknown: this schema does not establish compromise or containment.",
            },
        ],
        "notices": list(NOTICES),
    }


def text_report(report: dict[str, Any]) -> str:
    coverage = report["coverage"]
    lines = [
        f'{report["case_id"]} | SYNTHETIC TRANSCRIPT REVIEW',
        f'{coverage["observed"]}/{coverage["total_checks"]} checks observed; '
        f'{coverage["unverified"]} unknown.',
        "",
    ]
    if "provenance" in report:
        provenance = report["provenance"]
        lines.extend((
            "Fixture integrity: " + provenance["integrity"],
            "Fixture SHA-256: " + provenance["fixture_sha256"],
            "Manifest SHA-256: " + provenance["manifest_sha256"],
            "Authenticity: NOT ESTABLISHED",
            "",
        ))
    for item in report["checks"] + report["assessment"]:
        citations = ", ".join(item["evidence_ids"]) or "no supporting IDs"
        state = item["state"]
        if state == "UNVERIFIED":
            state += " / UNKNOWN"
        lines.append(f'{item["claim_id"]} | {state} | {item["label"]} | [{citations}]')
        if item.get("value") is not None:
            lines.append(f'  Value: {item["value"]}')
        lines.append(f'  {item["finding"]}')
        if item.get("related_claim_ids"):
            lines.append(f'  Related checks: {", ".join(item["related_claim_ids"])}')
    lines.extend(("", "Limits:", *(f"  - {notice}" for notice in report["notices"])))
    return "\n".join(lines)


def html_report(report: dict[str, Any]) -> str:
    """Self-contained, printable data-only HTML; no script, forms or remote resources."""
    esc = lambda value: escape(str(value), quote=True)
    coverage = report["coverage"]
    badges = {"OBSERVED": "observed", "INFERRED": "inferred", "UNVERIFIED": "unknown"}
    rows = []
    for item in report["checks"] + report["assessment"]:
        evidence = ", ".join(item["evidence_ids"]) or "None"
        finding = item["finding"]
        if item.get("related_claim_ids"):
            finding += " Related: " + ", ".join(item["related_claim_ids"])
        value = item.get("value")
        state = item["state"]
        label = "UNVERIFIED / UNKNOWN" if state == "UNVERIFIED" else state
        rows.append(
            f'<tr><th scope="row">{esc(item["claim_id"])}</th>'
            f'<td>{esc(item["label"])}</td>'
            f'<td><span class="badge {badges[state]}">{esc(label)}</span></td>'
            f'<td>{esc(value) if value is not None else "—"}</td>'
            f'<td>{esc(evidence)}</td><td>{esc(finding)}</td></tr>'
        )
    provenance = report.get("provenance")
    provenance_html = "<p>In-memory input; file integrity not checked.</p>"
    if provenance:
        provenance_html = (
            '<dl class="provenance">'
            f'<dt>Integrity</dt><dd>{esc(provenance["integrity"])}</dd>'
            f'<dt>Fixture</dt><dd>{esc(provenance["fixture_file"])}</dd>'
            f'<dt>SHA-256</dt><dd><code>{esc(provenance["fixture_sha256"])}</code></dd>'
            f'<dt>Manifest SHA-256</dt><dd><code>{esc(provenance["manifest_sha256"])}</code></dd>'
            '<dt>Authenticity</dt><dd>Not established</dd></dl>'
        )
    notices = "".join(f"<li>{esc(notice)}</li>" for notice in report["notices"])
    return """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'none';
style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>Synthetic transcript review</title><style>
:root{color-scheme:light;--navy:#12243d;--muted:#455a70;--line:#d5dee8}
*{box-sizing:border-box}body{margin:0;background:#f3f6fa;color:var(--navy);font:16px/1.5 system-ui,sans-serif}
main{max-width:1200px;margin:auto;padding:32px 22px 48px}
header{background:var(--navy);color:#fff;padding:28px;border-radius:15px}
.eyebrow{font-size:12px;letter-spacing:.13em;text-transform:uppercase;color:#b8d2e8}
h1{font-size:clamp(24px,5vw,38px);margin:5px 0}h2{font-size:20px;margin:0 0 16px}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(145px,1fr));gap:12px;margin-top:20px}
.card{background:#fff;border:1px solid var(--line);padding:17px;border-radius:11px}
.card b{font-size:32px;line-height:1.25;display:block}.muted{color:var(--muted)}
section{background:#fff;border:1px solid var(--line);margin-top:20px;padding:24px;border-radius:12px}
.table-wrap{overflow:auto}table{border-collapse:collapse;width:100%;min-width:790px;text-align:left}
th,td{border-bottom:1px solid var(--line);vertical-align:top;padding:12px 10px;font-size:14px}
thead th{background:#edf2f7}.badge{font-weight:700;font-size:11px;border-radius:5px;padding:4px 7px}
.observed{background:#d4f2e1;color:#134d2c}.inferred{background:#dce9ff;color:#164175}
.unknown{background:#fff2c6;color:#714a00}code{overflow-wrap:anywhere}
.provenance{display:grid;grid-template-columns:max-content minmax(0,1fr);gap:8px 20px}
.provenance dt{font-weight:700}.provenance dd{margin:0}
ul{padding-left:21px}li{padding:3px 0}
@media(max-width:560px){main{padding:12px}section,header{padding:15px}.provenance{display:block}dd{margin:0 0 12px!important}}
@media print{main{padding:0}body{background:#fff}header{color:#000;background:#fff;border:1px solid #ddd}
.eyebrow{color:#333}.table-wrap{overflow:visible}table{min-width:0}th,td{padding:6px;overflow-wrap:anywhere}section{break-inside:avoid}}
</style></head><body><main>""" + (
        '<header><div class="eyebrow">Offline · Synthetic exercise · Read-only</div>'
        f'<h1>{esc(report["case_id"])} — Transcript review</h1>'
        '<p>Evidence-linked observations and explicit uncertainty.</p></header>'
        f'<div class="cards"><div class="card"><span class="muted">Observed checks</span>'
        f'<b>{coverage["observed"]}/{coverage["total_checks"]}</b></div>'
        f'<div class="card"><span class="muted">Unknown checks</span><b>{coverage["unverified"]}</b></div>'
        f'<div class="card"><span class="muted">Input records</span><b>{report["input_records"]}</b></div></div>'
        '<section><h2>Evidence and assessment</h2><div class="table-wrap"><table>'
        '<thead><tr><th>Claim</th><th>Check</th><th>State</th><th>Value</th>'
        '<th>Evidence IDs</th><th>Meaning</th></tr></thead><tbody>'
        + "".join(rows) + '</tbody></table></div></section>'
        '<section><h2>Fixture provenance</h2>' + provenance_html + '</section>'
        '<section><h2>Scope and limitations</h2><ul>' + notices + '</ul></section>'
        '</main></body></html>'
    )


class SafeParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        # Never echo arbitrary arguments, paths or other potentially sensitive input.
        self.exit(2, "Invalid arguments. Run --help for supported options.\n")


def main(argv: list[str] | None = None) -> int:
    parser = SafeParser(description=__doc__)
    parser.add_argument("--fixture", default="case-0001.json",
                        help="case-NNNN.json in the local synthetic fixtures folder")
    parser.add_argument("--format", choices=("text", "json", "html"), default="text")
    args = parser.parse_args(argv)
    try:
        payload, provenance = verified_fixture(args.fixture)
        report = review(payload)
        report["provenance"] = provenance
    except ReviewError as exc:
        print(f"Review rejected: {exc}", file=sys.stderr)
        return 2
    if args.format == "json":
        print(json.dumps(report, indent=2))
    elif args.format == "html":
        print(html_report(report).encode("ascii", "xmlcharrefreplace").decode("ascii"))
    else:
        print(text_report(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
