# Offline transcript review

Review synthetic, already-captured terminal results without starting Kali, SSH, or a model. This component uses the same observation/inference distinction as the controller, but runs independently with the Python standard library.

## Run

From the repository root with Python 3.12+:

```sh
python -B transcript_review/review.py
python -B transcript_review/review.py --fixture case-0002.json --format json
python -B transcript_review/review.py --format html > review.html
python -B -m unittest discover -s transcript_review -p 'test_review.py' -v
```

On Windows, use `py -3.12` if Python is not on PATH.

`case-0001.json` includes three valid captures, one truncated capture and a missing backup record. The reviewer links the observations to evidence IDs and suggests reviewing the audit-service and pending-update records. Authentication-failure and backup checks remain unknown. `case-0002.json` has five complete captures and no triage flags, but the reviewer still makes no finding of compromise or containment.

## Evidence contract

Fixtures declare schema version 1, a synthetic case ID and typed evidence records. Each record has an evidence ID, collector category, capture state, exit status, truncation/timeout flags and captured streams. Accepted field formats are deliberately narrow:

| Category | Fictional output | Triage flag |
|---|---|---|
| Audit service | active, inactive, failed | not active |
| Firewall | enabled, disabled | disabled |
| Pending updates | security_updates_pending=N | N > 0 |
| Authentication failures | failed_signins=N; window_minutes=15 | N >= 5 |
| Backup verification | passed, failed | failed |

A report labels a value **OBSERVED** only when the capture is complete, successful, untruncated and has an accepted value consistent with any other matching records. A triage rule is **INFERRED**. Missing, incomplete, unsupported or contradictory captures are **UNVERIFIED** (unknown); malformed fixture schemas are rejected. The thresholds illustrate a triage policy; they are not calibrated detection thresholds.

Each fixture is verified against the exact SHA-256 digest in `fixtures/manifest.json`. To add a fictional case, use a filename such as `case-0003.json` and a matching `CASE-0003` ID, compute its file hash, and add the digest to the manifest. The reviewer rejects a missing or mismatching hash. The manifest is unsigned, so a matching digest does not establish origin or authenticity. Git keeps fixture bytes unchanged across platforms.

## Boundaries

Only fictional fixtures in the local fixtures directory are supported. Never put real incident records, passwords or personal logs in this demo. The synthetic marker is a declaration, not a provenance guarantee.

Reports export fixed field values and evidence IDs, never raw streams. This is an allowlisted projection, not a general-purpose secret scanner or anonymizer. stderr is not interpreted for warnings. The HTML report is static and contains no scripts or external resources.

The reviewer performs no commands, network access, model calls or archive writes. It does not change live-agent execution policy or note/evidence retention. Terminal output and any files you redirect it to may persist. Synthetic test results do not establish detection quality on real incidents.
