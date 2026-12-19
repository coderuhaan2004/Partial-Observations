import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from training.models.cel_cnn import DecoupledCNN
from training.common.training import evaluate_cel_models, train_cel_models
from training.config import CFG, SU_LOCATIONS
from training.scenario2.run import (
    MovingSUDataset,
    assign_positions,
    run_moving_su,
    split_by_position,
)
from training.common.training import (
    build_spectral_model,
    fit_spectral_model,
    predict_spectral_scores,
)


LOCATIONS = [SU_LOCATIONS[name] for name in ("su1", "su2", "su3")]
START = datetime(2026, 10, 18, 17, 0, tzinfo=timezone.utc)


def _moving_dataset(count=48):
    generator = torch.Generator().manual_seed(0)
    spectra = (54 + 3 * torch.randn(count, 32, 10, generator=generator)).half()
    labels = (torch.rand(count, 10, generator=generator) < 0.3).float()
    slots = np.arange(count) % 3
    return MovingSUDataset(spectra, labels, slots), slots


def _cfg(**overrides):
    return {
        **CFG,
        "device": "cpu",
        "n_epochs": 1,
        "batch_size": 16,
        "num_workers": 0,
        "seed": 0,
        **overrides,
    }


class PositionTests(unittest.TestCase):
    def test_assigns_positions_and_drops_frames_near_moves(self):
        timestamps = [START + timedelta(seconds=s) for s in (0, 50, 95, 105, 200)]
        moves = [START + timedelta(seconds=100)]
        positions = assign_positions(timestamps, moves, margin_s=10)
        np.testing.assert_array_equal(positions, [0, 0, -1, -1, 1])

    def test_rejects_unordered_moves(self):
        with self.assertRaises(ValueError):
            assign_positions([START], [START + timedelta(1), START], 0)

    def test_split_is_chronological_within_every_position(self):
        positions = np.repeat([0, -1, 1, 2], [20, 3, 20, 20])
        splits = split_by_position(positions, 3, val_split=0.15, test_split=0.15)
        for position in range(3):
            parts = [s[positions[s] == position] for s in splits.values()]
            self.assertEqual([len(p) for p in parts], [14, 3, 3])
            # train < val < test in time inside each position
            self.assertLess(parts[0].max(), parts[1].min())
            self.assertLess(parts[1].max(), parts[2].min())
        self.assertNotIn(20, np.concatenate(list(splits.values())))


class MovingSUDatasetTests(unittest.TestCase):
    def test_places_frame_in_its_slot_and_marks_only_that_slot(self):
        dataset, slots = _moving_dataset()
        spectra, label, available = dataset[4]
        self.assertEqual(spectra.shape, (3, 32, 10))
        self.assertEqual(available.tolist(), [i == slots[4] for i in range(3)])
        torch.testing.assert_close(spectra[slots[4]], dataset.spectra[4])
        torch.testing.assert_close(label, dataset.labels[4])

    def test_dropped_frames_cannot_be_loaded(self):
        dataset = MovingSUDataset(torch.zeros(2, 32, 10), torch.zeros(2, 10), [0, -1])
        with self.assertRaises(IndexError):
            dataset[1]


class SingleSUTrainingTests(unittest.TestCase):
    def test_spectral_models_train_with_one_available_su(self):
        dataset, _ = _moving_dataset()
        loader = DataLoader(dataset, batch_size=16)
        for name in ("SpectralGNN", "SpectralConcatMLP"):
            torch.manual_seed(0)
            model, history, _ = fit_spectral_model(
                build_spectral_model(name, LOCATIONS),
                loader,
                loader,
                dataset.labels,
                _cfg(),
                name,
                su_dropout=0.15,
                aux_weight=0.3 if name == "SpectralGNN" else 0.0,
            )
            self.assertTrue(np.isfinite(history[0]["train_loss"]))
            scores, _, _ = predict_spectral_scores(model, loader, "cpu")
            self.assertEqual(scores.shape, (48, 10))
            self.assertTrue(np.isfinite(scores).all())

    def test_unavailable_slots_do_not_change_spectral_predictions(self):
        dataset, slots = _moving_dataset()
        model = build_spectral_model("SpectralGNN", LOCATIONS).eval()
        batch = next(iter(DataLoader(dataset, batch_size=48)))
        changed = batch[0].clone().float()
        changed[~batch[2]] += 30
        with torch.no_grad():
            torch.testing.assert_close(
                model(batch[0].float(), su_mask=batch[2]),
                model(changed, su_mask=batch[2]),
            )

    def test_cel_uses_only_the_local_model_of_the_available_slot(self):
        dataset, slots = _moving_dataset()
        loader = DataLoader(dataset, batch_size=16)
        torch.manual_seed(0)
        models, history, _ = train_cel_models(
            loader, loader, dataset.labels, _cfg()
        )
        self.assertTrue(np.isfinite(history[0]["train_loss"]))
        # Make the local models differ, then check each sample's score comes
        # only from the model of its own slot.
        for model in models[1:]:
            for parameter in model.parameters():
                parameter.data.add_(0.5)
        scores, majority, _ = evaluate_cel_models(models, loader, "cpu")
        spectra = dataset.spectra.float()
        with torch.no_grad():
            expected = np.stack([
                torch.sigmoid(
                    models[slot](spectra[i:i + 1].unsqueeze(1))
                )[0].numpy()
                for i, slot in enumerate(slots)
            ])
        np.testing.assert_allclose(scores, expected, rtol=1e-4, atol=1e-5)
        np.testing.assert_array_equal(majority, expected >= 0.5)


def _write_experiment(directory, seconds_per_position=60, rate_hz=5):
    """Synthetic SU/PU files: one SU moved twice, PU tones in the IQ."""
    rng = np.random.default_rng(0)
    total = 3 * seconds_per_position
    pu_logs = []
    for pu in range(3):
        events = []
        for second in range(0, total + 2, 2):
            occupied = [False] * 10
            for channel in rng.choice(10, size=rng.integers(0, 3), replace=False):
                occupied[int(channel)] = True
            events.append({
                "timestamp": (START + timedelta(seconds=second)).strftime(
                    "%Y-%m-%dT%H:%M:%S+0000"
                ),
                "channel_occupation": occupied,
            })
        pu_logs.append(events)
    for pu, events in enumerate(pu_logs):
        (directory / f"pu-00{pu + 1}.json").write_text(json.dumps(events))

    def occupied_at(seconds):
        index = int(seconds // 2)
        return [
            any(log[index]["channel_occupation"][c] for log in pu_logs)
            for c in range(10)
        ]

    time = np.arange(1024) / 10e6
    with open(directory / "su-001.jsonl", "w") as file:
        for frame in range(total * rate_hz):
            seconds = 0.2 + frame / rate_hz
            occupied = occupied_at(seconds)
            iq = 30 * (rng.normal(size=1024) + 1j * rng.normal(size=1024))
            for channel in np.flatnonzero(occupied):
                iq += 400 * np.exp(2j * np.pi * (channel - 4.5) * 1e6 * time)
            file.write(json.dumps({
                "timestamp": (START + timedelta(seconds=seconds)).isoformat(),
                "frame_id": frame,
                "iq": np.stack([iq.real, iq.imag], axis=1).round().tolist(),
                "channels": occupied,
                "snr_db": [20.0 if o else None for o in occupied],
            }, separators=(",", ":")) + "\n")
    return [
        (START + timedelta(seconds=seconds_per_position * k)).isoformat()
        for k in (1, 2)
    ]


class EndToEndTests(unittest.TestCase):
    def test_trains_saves_and_reloads_without_retraining(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            data = tmp / "data"
            data.mkdir()
            moves = _write_experiment(data)
            kwargs = dict(
                overrides={"n_epochs": 2, "batch_size": 32, "device": "cpu",
                           "num_workers": 0},
                move_times=moves,
                move_margin_s=3.0,
            )
            metrics = run_moving_su(data, tmp / "trained", **kwargs)
            self.assertEqual(
                set(metrics["per_position_test_metrics"]["SpectralGNN"]),
                {"left", "center", "right"},
            )
            self.assertEqual(metrics["loaded_from_checkpoint"], [])
            for split in ("train", "val", "test"):
                counts = [p[f"{split}_samples"] for p in metrics["positions"].values()]
                self.assertTrue(all(count > 0 for count in counts))
            for name in ("comparison_metrics.json", "extended_metrics.json",
                         "test_per_position.png", "spectral_gnn_best.pt",
                         "cel_cnn_best.pt", "spectral_concat_mlp_best.pt"):
                self.assertTrue((tmp / "trained" / name).is_file(), name)

            reloaded = run_moving_su(
                data, tmp / "reloaded", pretrained_dir=tmp / "trained", **kwargs
            )
            self.assertEqual(
                sorted(reloaded["loaded_from_checkpoint"]),
                ["CEL-CNN", "SpectralConcatMLP", "SpectralGNN"],
            )
            for name in ("CEL-CNN", "SpectralGNN", "SpectralConcatMLP"):
                self.assertAlmostEqual(
                    reloaded["test_metrics"][name]["f1"],
                    metrics["test_metrics"][name]["f1"],
                )


if __name__ == "__main__":
    unittest.main()
