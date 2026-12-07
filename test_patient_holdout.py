import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader

from patient_holdout import Scans, combined, run, split_rows


class HoldoutTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        rows = []
        for patient in range(20):
            for visit in range(2):
                value = patient * 2 + visit
                name = f"{value}.png"
                Image.new("RGB", (8, 8), (value, value, value)).save(self.root / name)
                rows.append((f"P{patient:02d}", name, value, 120, 200, patient % 2))
        self.frame = pd.DataFrame(rows, columns=["patient_id", "image_path", "age", "bp", "cholesterol", "label"])
        self.csv = self.root / "scans.csv"
        self.frame.to_csv(self.csv, index=False)

    def test_repeated_visits_stay_with_their_patient(self):
        train, test = split_rows(self.csv)
        self.assertTrue(set(train.patient_id).isdisjoint(test.patient_id))
        self.assertEqual((16, 4), (train.patient_id.nunique(), test.patient_id.nunique()))
        self.assertEqual((32, 8), (len(train), len(test)))

    def test_image_and_tabular_features_travel_together_when_shuffled(self):
        train, _ = split_rows(self.csv)
        encoder = torch.nn.Sequential(torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten())
        features, labels = combined(DataLoader(Scans(train), batch_size=3, shuffle=True), encoder)
        np.testing.assert_allclose(features[:, 0], features[:, 3] * 255, atol=0.001)
        np.testing.assert_array_equal(labels, (features[:, 0].astype(int) // 2) % 2)

    def test_duplicate_file_cannot_cross_patient_ids(self):
        self.frame.loc[2, "image_path"] = self.frame.loc[0, "image_path"]
        self.frame.to_csv(self.csv, index=False)
        with self.assertRaisesRegex(ValueError, "different patient"):
            split_rows(self.csv)

    def test_end_to_end_fit_reports_holdout_denominator(self):
        result = run(self.csv, epochs=1)
        self.assertEqual(result["holdout_rows"], 8)
        self.assertEqual(result["row_accuracy"], result["correct_holdout_rows"] / 8)
        self.assertEqual(set(result["holdout_predictions"]), {"training_majority", "tabular_only", "image_and_tabular"})
        for counts in result["holdout_predictions"].values():
            self.assertEqual(counts["true_negative"] + counts["true_positive"], counts["correct"])
            self.assertEqual(counts["correct"] + counts["false_positive"] + counts["false_negative"], 8)
        self.assertEqual(result["correct_holdout_rows"], result["holdout_predictions"]["image_and_tabular"]["correct"])


if __name__ == "__main__":
    unittest.main()
