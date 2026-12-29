from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from training import dataset_audit


class DatasetAuditTests(unittest.TestCase):
    def test_corrected_volume_range_gate(self) -> None:
        fen = "4k3/8/8/8/8/8/3Q4/4K3 w - - 0 1"
        other = fen.replace("0 1", "1 2")
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = root / "positions_000000.csv"
            manifest = root / "provenance.json"
            def bind():
                policy = dict(version=1, identity="all six FEN fields", spread_cp=100, depth=6,
                              scope="one volume", pov="white", reset="ucinewgame per position", mate_cp=3000)
                ref = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                manifest.write_text(json.dumps(dict(producer="ShakeyBotData", corrections=dict(policy=policy),
                                                    parts=[{"files": {path.name: ref}}])))
            for sqlite in (False, True):
                args = dataset_audit.build_parser().parse_args([
                    "--input", str(path), "--report", str(root / "report.json"),
                    "--provenance", str(manifest), "--augment-horizontal-flip",
                    "--min-validation-rows", "0",
                ])
                if sqlite:
                    args.duplicate_db = str(root / "duplicates.sqlite")
                path.write_text(f"board,cp\n{fen},0\n{fen},-0.49\n{fen},0.50\n{other},-5\n")
                bind()
                report, passed = dataset_audit.audit(args)
                self.assertTrue(passed, report["failures"])
                self.assertEqual(report["duplicates"]["exact_duplicates"], 2)
                path.write_text(path.read_text().replace("0.50", "0.51"))
                report, passed = dataset_audit.audit(args)
                self.assertFalse(passed)
                self.assertIn("hash mismatch", report["failures"][0])
                bind()
                report, passed = dataset_audit.audit(args)
                self.assertFalse(passed)
                self.assertEqual(report["duplicates"]["exact_conflicts"], 1)

    def test_rejections_and_label_conflicts_fail_gate(self) -> None:
        original = "4k3/8/8/8/8/8/3Q4/4K3 w - - 0 1"
        color = "4k3/3q4/8/8/8/8/8/4K3 b - - 0 1"
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "bad.csv"
            path.write_text(
                "board,cp\n"
                f"{original},9.25\n"
                f"{color},9.25\n"
                f"{original},10.0\n"
                f"{original},nan\n",
                encoding="utf-8",
            )
            args = dataset_audit.build_parser().parse_args([
                "--input", str(path), "--report", str(Path(temporary) / "report.json"),
                "--validation-permille", "300", "--augment-horizontal-flip",
            ])
            report, passed = dataset_audit.audit(args)
            self.assertFalse(passed)
            self.assertEqual(report["rows"], {"total": 4, "accepted": 3, "rejected": 1, "clipped": 0})
            self.assertEqual(report["duplicates"]["exact_conflicts"], 1)
            self.assertGreaterEqual(report["duplicates"]["symmetry_conflicts"], 2)
            self.assertEqual(len(report["source_files"][0]["sha256"]), 64)

    def test_sqlite_tracking_and_provenance_gate(self) -> None:
        tests = Path(__file__).resolve().parent
        with tempfile.TemporaryDirectory() as temporary:
            temp = Path(temporary)
            args = dataset_audit.build_parser().parse_args([
                "--input", str(tests / "golden_valid.csv"), "--report", str(temp / "report.json"),
                "--provenance", str(tests / "golden_provenance.json"), "--require-provenance",
                "--duplicate-db", str(temp / "duplicates.sqlite"), "--validation-permille", "300",
                "--augment-horizontal-flip",
            ])
            report, passed = dataset_audit.audit(args)
            self.assertTrue(passed)
            self.assertEqual(report["missing_provenance_fields"], [])
            self.assertTrue(report["duplicates"]["tracking_complete"])

    def test_provenance_schema_is_documented_fixture(self) -> None:
        path = Path(__file__).resolve().parent / "golden_provenance.json"
        provenance = json.loads(path.read_text(encoding="utf-8"))
        self.assertFalse([field for field in dataset_audit.PROVENANCE_FIELDS if not provenance.get(field)])


if __name__ == "__main__":
    unittest.main()
