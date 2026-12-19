import unittest

import torch
from torch.utils.data import DataLoader, TensorDataset

from training.config import CFG, SU_LOCATIONS
from training.models.spectral_concat_mlp import SpectralConcatMLP
from training.models.spectral_gnn import SpectralGNN, reference_to_noise_floor
from training.common.training import (
    SPECTRAL_MODEL_VARIANTS,
    build_spectral_model,
    fit_spectral_model,
    predict_spectral_scores,
    sample_su_mask,
)


LOCATIONS = [SU_LOCATIONS[name] for name in ("su1", "su2", "su3")]


def _spectra(batch=4):
    # Noise floor near 54 dB, like the measured hardware PSD grids.
    return 54 + 3 * torch.randn(batch, 3, 32, 10)


class SpectralGNNTests(unittest.TestCase):
    def test_returns_global_and_local_logits(self):
        model = SpectralGNN(LOCATIONS).eval()
        logits, local = model(_spectra(), return_local=True)
        self.assertEqual(logits.shape, (4, 10))
        self.assertEqual(local.shape, (4, 3, 10))

    def test_masked_su_does_not_change_the_fused_decision(self):
        model = SpectralGNN(LOCATIONS).eval()
        spectra = _spectra()
        mask = torch.tensor([[True, True, False]] * 4)
        changed = spectra.clone()
        changed[:, 2] += 30
        with torch.no_grad():
            torch.testing.assert_close(
                model(spectra, su_mask=mask), model(changed, su_mask=mask)
            )

    def test_mean_fusion_variant_runs_with_a_missing_su(self):
        model = SpectralGNN(LOCATIONS, fusion="mean").eval()
        mask = torch.tensor([[False, True, True]] * 4)
        self.assertTrue(torch.isfinite(model(_spectra(), su_mask=mask)).all())

    def test_noise_floor_reference_removes_receiver_gain_offset(self):
        spectra = _spectra()
        torch.testing.assert_close(
            reference_to_noise_floor(spectra),
            reference_to_noise_floor(spectra + 12.0),
        )

    def test_is_smaller_than_the_three_cel_cnns(self):
        model = SpectralGNN(LOCATIONS)
        self.assertLess(sum(p.numel() for p in model.parameters()), 47790)


class SpectralConcatMLPTests(unittest.TestCase):
    def test_forward_shape_and_zero_filled_missing_su(self):
        model = SpectralConcatMLP().eval()
        spectra = _spectra()
        mask = torch.tensor([[True, False, True]] * 4)
        changed = spectra.clone()
        changed[:, 1] += 30
        with torch.no_grad():
            logits = model(spectra, su_mask=mask)
            torch.testing.assert_close(logits, model(changed, su_mask=mask))
        self.assertEqual(logits.shape, (4, 10))


class SpectralTrainingTests(unittest.TestCase):
    def test_su_dropout_never_removes_more_than_one_su(self):
        mask = sample_su_mask(1000, 3, 0.5, torch.Generator().manual_seed(0))
        self.assertTrue(((~mask).sum(dim=1) <= 1).all())
        self.assertGreater((~mask).any(dim=1).float().mean().item(), 0.4)

    def test_every_variant_trains_one_epoch_and_predicts(self):
        spectra = _spectra(16).half()
        labels = (torch.rand(16, 10) > 0.7).float()
        loader = DataLoader(TensorDataset(spectra, labels), batch_size=8)
        cfg = {**CFG, "device": "cpu", "n_epochs": 1, "log_every": 1}
        for name, variant in SPECTRAL_MODEL_VARIANTS.items():
            with self.subTest(model=name):
                model, history, _ = fit_spectral_model(
                    build_spectral_model(name, LOCATIONS),
                    loader,
                    loader,
                    labels,
                    cfg,
                    name,
                    su_dropout=variant["su_dropout"],
                    aux_weight=variant["aux_weight"],
                )
                scores, truth, _ = predict_spectral_scores(
                    model, loader, "cpu", su_available=[True, False, True]
                )
                self.assertEqual(len(history), 1)
                self.assertEqual(scores.shape, (16, 10))
                self.assertEqual(truth.shape, (16, 10))


if __name__ == "__main__":
    unittest.main()
