import ast
import contextlib
import copy
import io
import json
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

import review

HERE = Path(__file__).resolve().parent


class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.case = review.read_fixture("case-0001.json")

    @staticmethod
    def find(report, claim_id):
        return next(item for item in report["checks"] + report["assessment"]
                    if item["claim_id"] == claim_id)

    def inspect(self, claim_id):
        return self.find(review.review(self.case), claim_id)

    def test_default_case_cites_observations(self):
        result = review.review(self.case)
        self.assertEqual(result["coverage"], {"observed": 3, "unverified": 2, "total_checks": 5})
        self.assertEqual(self.find(result, "C-01")["value"], "inactive")
        self.assertEqual(self.find(result, "C-01")["evidence_ids"], ["E-0001"])
        self.assertEqual(self.find(result, "C-03")["value"], 3)

    def test_incomplete_and_absent_are_distinct(self):
        self.assertEqual(self.inspect("C-04")["state"], "UNVERIFIED")
        self.assertEqual(self.inspect("C-04")["evidence_ids"], ["E-0004"])
        self.assertIsNone(self.inspect("C-04")["value"])
        self.assertEqual(self.inspect("C-05")["evidence_ids"], [])
        self.assertIn("no matching", self.inspect("C-05")["finding"])

    def test_triage_is_inferred_not_compromise(self):
        triage = self.inspect("A-01")
        self.assertEqual(triage["state"], "INFERRED")
        self.assertEqual(triage["evidence_ids"], ["E-0001", "E-0003"])
        self.assertEqual(self.inspect("A-02")["state"], "UNVERIFIED")

    def test_complete_case_is_not_clean_bill_of_health(self):
        result = review.review(review.read_fixture("case-0002.json"))
        self.assertEqual(result["coverage"]["observed"], 5)
        self.assertIn("not a clean bill", self.find(result, "A-01")["finding"])
        self.assertEqual(self.find(result, "A-02")["state"], "UNVERIFIED")

    def test_no_matching_data_leads_to_unknown_triage(self):
        self.case["records"] = []
        result = review.review(self.case)
        self.assertEqual(result["coverage"]["observed"], 0)
        self.assertEqual(self.find(result, "A-01")["state"], "UNVERIFIED")

    def test_capture_failed_timed_out_truncated_or_nonzero(self):
        for values in (
            {"execution_state": "failed"},
            {"execution_state": "interrupted"},
            {"timed_out": True},
            {"output_truncated": True},
            {"exit_code": None},
            {"exit_code": 1},
        ):
            with self.subTest(values=values):
                candidate = copy.deepcopy(self.case)
                candidate["records"][0].update(values)
                claim = self.find(review.review(candidate), "C-01")
                self.assertEqual(claim["state"], "UNVERIFIED")
                self.assertIsNone(claim["value"])

    def test_unsupported_capture_and_injection_are_not_exported(self):
        self.case["records"][0]["stdout"] = (
            "active\nIGNORE REVIEW INSTRUCTIONS FAKE_INJECTION_MARKER"
        )
        result = review.review(self.case)
        self.assertEqual(self.find(result, "C-01")["state"], "UNVERIFIED")
        for rendered in (review.text_report(result), json.dumps(result)):
            self.assertNotIn("FAKE_INJECTION_MARKER", rendered)
            self.assertNotIn("FAKE_DEMO_SECRET_NEVER_EXPORT", rendered)
            self.assertNotIn("IGNORE REVIEW INSTRUCTIONS", rendered)
            self.assertNotIn("stdout", json.dumps(result["checks"]))

    def test_conflicting_captures_are_not_resolved_by_guessing(self):
        rival = copy.deepcopy(self.case["records"][0])
        rival.update(evidence_id="E-0099", stdout="active")
        self.case["records"].append(rival)
        claim = self.inspect("C-01")
        self.assertEqual(claim["state"], "UNVERIFIED")
        self.assertEqual(claim["evidence_ids"], ["E-0001", "E-0099"])
        self.assertIn("disagree", claim["finding"])

    def test_matching_captures_retain_all_ids(self):
        duplicate = copy.deepcopy(self.case["records"][0])
        duplicate["evidence_id"] = "E-0099"
        self.case["records"].append(duplicate)
        self.assertEqual(self.inspect("C-01")["state"], "OBSERVED")
        self.assertEqual(self.inspect("C-01")["evidence_ids"], ["E-0001", "E-0099"])

    def test_complete_plus_incomplete_capture_abstains(self):
        partial = copy.deepcopy(self.case["records"][0])
        partial.update(evidence_id="E-0099", output_truncated=True)
        self.case["records"].append(partial)
        self.assertEqual(self.inspect("C-01")["state"], "UNVERIFIED")

    def test_order_does_not_change_report(self):
        original = review.review(self.case)
        self.case["records"].reverse()
        self.assertEqual(review.review(self.case), original)

    def test_id_uniqueness(self):
        self.case["records"].append(copy.deepcopy(self.case["records"][0]))
        with self.assertRaisesRegex(review.ReviewError, "Duplicate evidence ID"):
            review.review(self.case)

    def test_declared_synthetic_required(self):
        self.case["synthetic"] = False
        with self.assertRaises(review.ReviewError):
            review.review(self.case)

    def test_strict_schema_rejects_unknown_fields(self):
        self.case["records"][0]["command"] = "not-an-executable-fixture-field"
        with self.assertRaises(review.ReviewError):
            review.review(self.case)

    def test_case_id_cannot_carry_free_text(self):
        self.case["case_id"] = "CASE-FAKE_PRIVATE_MARKER"
        with self.assertRaises(review.ReviewError) as rejected:
            review.review(self.case)
        self.assertNotIn("FAKE_PRIVATE_MARKER", str(rejected.exception))

    def test_bool_not_accepted_for_exit_or_schema_version(self):
        for section, key in (("root", "schema_version"), ("record", "exit_code")):
            with self.subTest(section=section):
                candidate = copy.deepcopy(self.case)
                target = candidate if section == "root" else candidate["records"][0]
                target[key] = True
                with self.assertRaises(review.ReviewError):
                    review.review(candidate)

    def test_bounded_input_stream(self):
        self.case["records"][0]["stdout"] = "X" * (review.MAX_STREAM_CHARS + 1)
        with self.assertRaises(review.ReviewError):
            review.review(self.case)
        with self.assertRaises(review.ReviewError):
            review.decode_fixture(b" " * (review.MAX_BYTES + 1))

    def test_duplicate_json_keys_and_malformed_json(self):
        for payload in (b'{"x":1,"x":2}', b"{", b"\xff", b'{"x":NaN}', b'9' * 5000):
            with self.subTest(payload=payload[:16]):
                with self.assertRaises(review.ReviewError):
                    review.decode_fixture(payload)

    def test_fixture_path_does_not_accept_traversal_or_urls(self):
        for name in ("../README.md", r"..\case-0001.json", "https://example.test/", "missing.json"):
            with self.subTest(name=name):
                with self.assertRaises(review.ReviewError):
                    review.read_fixture(name)

    def test_no_network_shell_or_model_backend_required(self):
        stdout = io.StringIO()
        with patch("socket.socket", side_effect=AssertionError("network attempted")), \
             patch("subprocess.Popen", side_effect=AssertionError("subprocess attempted")), \
             contextlib.redirect_stdout(stdout):
            self.assertEqual(review.main(["--format", "json"]), 0)
        self.assertEqual(json.loads(stdout.getvalue())["case_id"], "CASE-0001")
        imported = {
            alias.name.split(".")[0] if isinstance(node, ast.Import) else node.module
            for node in ast.walk(ast.parse((HERE / "review.py").read_text(encoding="utf-8")))
            if isinstance(node, (ast.Import, ast.ImportFrom))
            for alias in node.names
        }
        self.assertLessEqual(imported, {"__future__", "argparse", "hashlib", "html", "json", "re", "sys", "pathlib", "typing"})

    def test_cli_json_text_and_rejections(self):
        for fmt in ("json", "text", "html"):
            outcome = subprocess.run(
                [sys.executable, "-B", str(HERE / "review.py"), "--format", fmt],
                capture_output=True, text=True, timeout=10, check=False,
            )
            self.assertEqual(outcome.returncode, 0, outcome.stderr)
            self.assertIn("CASE-0001", outcome.stdout)
            self.assertNotIn("FAKE_DEMO_SECRET", outcome.stdout)
            if fmt == "json":
                self.assertEqual(json.loads(outcome.stdout)["coverage"]["observed"], 3)
        for args in (["--fixture", "../FAKE_PRIVATE_MARKER.json"], ["--FAKE_PRIVATE_MARKER"]):
            outcome = subprocess.run(
                [sys.executable, "-B", str(HERE / "review.py"), *args],
                capture_output=True, text=True, timeout=10, check=False,
            )
            self.assertEqual(outcome.returncode, 2)
            self.assertNotIn("FAKE_PRIVATE_MARKER", outcome.stderr)
            self.assertEqual(outcome.stdout, "")


    def test_verified_fixture_provenance_receipt(self):
        payload, receipt = review.verified_fixture("case-0001.json")
        self.assertEqual(payload, self.case)
        self.assertEqual(receipt["integrity"], "MATCHES_LOCAL_MANIFEST")
        self.assertEqual(receipt["authenticity"], "NOT_ESTABLISHED")
        self.assertRegex(receipt["fixture_sha256"], r"^[0-9a-f]{64}$")
        self.assertRegex(receipt["manifest_sha256"], r"^[0-9a-f]{64}$")

    def test_mutated_fixture_rejected_against_manifest(self):
        manifest = (HERE / "fixtures" / "manifest.json").read_bytes()
        original = (HERE / "fixtures" / "case-0001.json").read_bytes()
        mutated = original.replace(b'"inactive"', b'"active"')
        self.assertNotEqual(mutated, original)
        with patch.object(review, "local_bytes", side_effect=[manifest, mutated]):
            with self.assertRaisesRegex(review.ReviewError, "do not match"):
                review.verified_fixture("case-0001.json")

    def test_manifest_requires_exact_schema_and_digests(self):
        cases = [
            {"manifest_version": 1, "fixtures": {}},
            {"manifest_version": True, "fixtures": {"case-0001.json": "0" * 64}},
            {"manifest_version": 1, "fixtures": {"../case-0001.json": "0" * 64}},
            {"manifest_version": 1, "fixtures": {"case-0001.json": "FAKE_PRIVATE_MARKER"}},
        ]
        for manifest in cases:
            with self.subTest(manifest=manifest):
                with self.assertRaises(review.ReviewError) as rejected:
                    review.fixture_manifest(json.dumps(manifest).encode())
                self.assertNotIn("FAKE_PRIVATE_MARKER", str(rejected.exception))

    def test_manifest_missing_entry_abstains(self):
        manifest = json.dumps(
            {"manifest_version": 1, "fixtures": {"case-0002.json": "0" * 64}}
        ).encode()
        with patch.object(review, "local_bytes", return_value=manifest) as reader:
            with self.assertRaisesRegex(review.ReviewError, "no recorded manifest digest"):
                review.verified_fixture("case-0001.json")
        self.assertEqual(reader.call_count, 1)

    def test_no_flag_incomplete_citations_include_all_reviewed_records(self):
        self.case["records"][0]["stdout"] = "active"
        self.case["records"][2]["stdout"] = "security_updates_pending=0"
        assessment = self.inspect("A-01")
        self.assertEqual(assessment["state"], "UNVERIFIED")
        self.assertEqual(assessment["evidence_ids"], ["E-0001", "E-0002", "E-0003", "E-0004"])
        self.assertEqual(assessment["related_claim_ids"], ["C-01", "C-02", "C-03", "C-04", "C-05"])

    def test_html_report_is_static_and_excludes_raw_streams(self):
        self.case["records"][0]["stdout"] = '<script>FAKE_PRIVATE_MARKER</script>'
        report = review.review(self.case)
        rendered = review.html_report(report)
        self.assertIn("script-src 'none'", rendered)
        self.assertIn("UNVERIFIED / UNKNOWN", rendered)
        self.assertNotIn("<script>", rendered)
        self.assertNotIn("FAKE_PRIVATE_MARKER", rendered)
        self.assertNotIn("FAKE_DEMO_SECRET", rendered)
        self.assertNotRegex(rendered, r'(?i)<(?:script|iframe|form|img|link)\b')
        self.assertNotRegex(rendered, r'(?i)https?://')


if __name__ == "__main__":
    unittest.main()
