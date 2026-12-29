from __future__ import annotations

import json
import math
from pathlib import Path
import unittest

from training import dataset_contract as contract


HERE = Path(__file__).resolve().parent


class DatasetContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cases = json.loads((HERE / "golden_cases.json").read_text(encoding="utf-8"))

    def test_golden_valid_positions_and_buckets(self) -> None:
        for case in self.cases["valid"]:
            with self.subTest(fen=case["fen"]):
                contract.validate_training_example(case["fen"], case["raw_pawns"])
                self.assertEqual(contract.validation_bucket(case["fen"], True), case["bucket"])

    def test_golden_invalid_positions(self) -> None:
        for case in self.cases["invalid"]:
            with self.subTest(fen=case["fen"]):
                with self.assertRaisesRegex(ValueError, case["error"]):
                    contract.validate_training_example(case["fen"], case["raw_pawns"])

    def test_raw_label_must_be_finite(self) -> None:
        fen = self.cases["valid"][0]["fen"]
        for raw in (math.nan, math.inf, -math.inf):
            with self.subTest(raw=raw):
                with self.assertRaisesRegex(ValueError, "finite"):
                    contract.validate_training_example(fen, raw)

    def test_target_units_and_clipping(self) -> None:
        self.assertEqual(contract.normalize_label(1.25, "cp_clip", 3000.0, 30.0, 30.0), (1.25 / 30.0, False))
        self.assertEqual(contract.normalize_label(40.0, "cp_clip", 3000.0, 30.0, 30.0), (1.0, True))
        self.assertEqual(contract.normalize_label(-40.0, "cp_clip", 3000.0, 30.0, 30.0), (-1.0, True))

    def test_augmentation_target_and_split_invariants(self) -> None:
        fen = "4k3/8/8/8/8/8/3Q4/4K3 w - - 0 1"
        color = contract.color_flip_fen_vertical(fen)
        horizontal = contract.horizontal_flip_fen(fen)
        both = contract.color_flip_fen_vertical(horizontal)
        key = contract.symmetry_canonical_split_key(fen, True)
        for transformed in (color, horizontal, both):
            contract.validate_fen(transformed)
            self.assertEqual(contract.symmetry_canonical_split_key(transformed, True), key)
            self.assertEqual(contract.validation_bucket(transformed, True), contract.validation_bucket(fen, True))
        identity, sign = contract.canonical_example_identity(fen, True)
        color_identity, color_sign = contract.canonical_example_identity(color, True)
        self.assertEqual(identity, color_identity)
        self.assertEqual(9.25 * sign, -9.25 * color_sign)

    def test_horizontal_castling_position_is_not_augmented(self) -> None:
        fen = self.cases["valid"][0]["fen"]
        self.assertFalse(contract.can_horizontal_flip_fen(fen))
        with self.assertRaisesRegex(ValueError, "castling rights"):
            contract.horizontal_flip_fen(fen)

    def test_csv_parser_rejects_nonfinite_and_malformed_labels(self) -> None:
        for line in ("no comma", "fen,", "fen,nan", "fen,inf", "fen,not-a-number"):
            with self.subTest(line=line):
                with self.assertRaises(ValueError):
                    contract.parse_csv_row(line)


if __name__ == "__main__":
    unittest.main()
