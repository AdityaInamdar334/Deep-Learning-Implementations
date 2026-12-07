"""Unit tests for the Chronos-3 concert-rush companion lab."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

import lab  # noqa: E402


class TestChronosConcertLab(unittest.TestCase):
    def test_synthetic_data_determinism_and_schedule(self):
        df1, events1 = lab.synthetic_data(42)
        df2, events2 = lab.synthetic_data(42)
        pd.testing.assert_frame_equal(df1, df2)
        self.assertEqual(events1, events2)
        self.assertEqual(len(df1), 7 * (lab.TRAIN_WEEKS + lab.MAX_FOLDS))
        self.assertEqual(len(events1), 16)
        self.assertTrue((df1["target"] >= 0).all())
        for ev in events1:
            self.assertEqual(ev.date - ev.known_at, pd.Timedelta(days=10))

    def test_notes_and_offset_parsing(self):
        dataset, events = lab.synthetic_data(42)
        # Fold 0 has a concert; Fold 1 is a quiet week.
        split0 = lab.TRAIN_WEEKS * lab.HORIZON
        cutoff0 = dataset["timestamp"].iloc[split0 - 1]
        dates0 = pd.date_range(cutoff0 + pd.Timedelta(days=1), periods=lab.HORIZON)
        notes0 = lab.notes_for_window(events, cutoff0, dates0)
        self.assertEqual(notes0["no_note"], "")
        self.assertIsNone(lab.note_offset(notes0["no_note"], dates0))
        correct_off = lab.note_offset(notes0["correct_note"], dates0)
        wrong_off = lab.note_offset(notes0["wrong_note"], dates0)
        self.assertIsNotNone(correct_off)
        self.assertEqual(wrong_off, correct_off + 1)

        with self.assertRaises(ValueError):
            lab.note_offset("Unexpected free-form text.", dates0)
        with self.assertRaises(ValueError):
            lab.note_offset("Concert across the street on 2099-01-01.", dates0)

    def test_fit_reference_and_quantile_ordering(self):
        dataset, events = lab.synthetic_data(42)
        split = lab.TRAIN_WEEKS * lab.HORIZON
        history = dataset.iloc[:split].copy()
        cutoff = history["timestamp"].iloc[-1]
        dates = pd.date_range(cutoff + pd.Timedelta(days=1), periods=lab.HORIZON)

        coeffs, res_q = lab.fit_reference(history, events, cutoff)
        self.assertEqual(len(coeffs), 8)
        # Historical concert uplift should be near the synthetic mean (~35).
        self.assertGreater(coeffs[-1], 25.0)
        self.assertLess(coeffs[-1], 45.0)

        q_none = lab.reference_predict(dates, None, coeffs, res_q)
        q_event = lab.reference_predict(dates, 3, coeffs, res_q)
        self.assertEqual(q_none.shape, (lab.HORIZON, 3))
        self.assertTrue(np.all(q_none[:, 0] <= q_none[:, 1]))
        self.assertTrue(np.all(q_none[:, 1] <= q_none[:, 2]))
        self.assertGreater(q_event[3, 1] - q_none[3, 1], 25.0)
        self.assertAlmostEqual(q_event[0, 1], q_none[0, 1], places=6)

    def test_saved_example_outputs_ordering(self):
        ref_metrics = pd.read_csv(LAB_DIR / "example-output" / "metrics.csv")
        chronos_metrics = pd.read_csv(LAB_DIR / "example-chronos-output" / "metrics.csv")

        for metrics in (ref_metrics, chronos_metrics):
            all_mae = metrics[metrics["slice"] == "all"].set_index("arm")["mae"]
            concert_mae = metrics[metrics["slice"] == "concert_day"].set_index("arm")["mae"]
            self.assertLess(all_mae["correct_note"], all_mae["no_note"])
            self.assertLess(all_mae["no_note"], all_mae["wrong_note"])
            self.assertLess(concert_mae["correct_note"], concert_mae["no_note"])


if __name__ == "__main__":
    unittest.main()
