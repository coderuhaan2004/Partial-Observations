import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from dataset_analysis import analyze_dataset, summarize_dataset


class DatasetAnalysisTests(unittest.TestCase):
    def _write_dataset(self, root):
        start = datetime(2026, 1, 1, tzinfo=timezone.utc)
        pu_events = {
            "pu-001": [
                (0, 5, [True, False]),
                (5, 5, [False, False]),
            ],
            "pu-002": [
                (2, 5, [True, True]),
                (7, 3, [False, False]),
            ],
            "pu-003": [
                (0, 10, [False, False]),
            ],
        }
        for pu_id, events in pu_events.items():
            records = [
                {
                    "timestamp": (start + timedelta(seconds=offset)).isoformat(),
                    "duration_s": duration,
                    "channel_occupation": state,
                    "channel_indices": [
                        index for index, occupied in enumerate(state) if occupied
                    ],
                }
                for offset, duration, state in events
            ]
            if pu_id == "pu-003":
                (root / f"{pu_id}.json").write_text(json.dumps(records))
            else:
                with (root / f"{pu_id}.jsonl").open(
                    "w", encoding="utf-8"
                ) as file:
                    for record in records:
                        file.write(json.dumps(record) + "\n")

        for su_index in range(1, 4):
            with (root / f"su-{su_index:03d}.jsonl").open(
                "w", encoding="utf-8"
            ) as file:
                for frame_index in range(2):
                    timestamp = start + timedelta(seconds=frame_index * 2)
                    frame = {
                        "timestamp": timestamp.isoformat(),
                        "frame_id": frame_index,
                        "snr_db": [10.0, None],
                        "iq": [],
                    }
                    if su_index != 3:
                        frame["channels"] = [True, frame_index == 1]
                    file.write(json.dumps(frame) + "\n")

    def test_summary_accounts_for_overlapping_pu_intervals_once(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            data_dir = Path(temporary_directory)
            self._write_dataset(data_dir)

            summary = summarize_dataset(data_dir)

            self.assertEqual(len(summary["su_rows"]), 3)
            self.assertEqual(len(summary["pu_rows"]), 3)
            self.assertAlmostEqual(
                summary["channel_rows"][0]["global_occupancy_seconds"], 7.0
            )
            self.assertAlmostEqual(
                summary["channel_rows"][0]["global_occupancy_fraction"], 0.7
            )
            self.assertEqual(summary["su_rows"][0]["snr_value_count"], 2)

    def test_report_writes_tables_text_and_plots(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            data_dir = root / "dataset"
            output_dir = root / "summary"
            data_dir.mkdir()
            self._write_dataset(data_dir)

            analyze_dataset(data_dir, output_dir)

            expected_files = {
                "su_summary.csv",
                "pu_summary.csv",
                "channel_summary.csv",
                "summary.txt",
                "channel_occupancy.png",
                "pu_channel_occupancy.png",
                "snr_distribution.png",
            }
            self.assertEqual(expected_files, {path.name for path in output_dir.iterdir()})


if __name__ == "__main__":
    unittest.main()
