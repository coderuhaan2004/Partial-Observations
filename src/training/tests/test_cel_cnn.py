import unittest

import torch
from torch.utils.data import DataLoader, TensorDataset

from training.common.training import _collect_predictions, aggregate_cel_models
from training.models.cel_cnn import DecoupledCNN


class DecoupledCNNTests(unittest.TestCase):
    def test_forward_returns_one_logit_per_channel(self):
        model = DecoupledCNN(n_ch=10, filters_per_channel=2).eval()
        logits = model(torch.randn(4, 1, 32, 10))
        self.assertEqual(logits.shape, (4, 10))

    def test_collaboration_averages_shared_and_aligned_channel_weights(self):
        models = [DecoupledCNN(n_ch=2, filters_per_channel=1) for _ in range(2)]
        with torch.no_grad():
            models[0].shared_conv.bias.fill_(1)
            models[1].shared_conv.bias.fill_(3)
            models[0].conv2.bias.copy_(torch.tensor([1.0, 2.0]))
            models[1].conv2.bias.copy_(torch.tensor([3.0, 4.0]))
            models[0].heads[0].bias.fill_(2)
            models[1].heads[0].bias.fill_(6)

        aggregate_cel_models(models)

        self.assertTrue(torch.equal(
            models[0].shared_conv.bias,
            torch.tensor([2.0] * 40),
        ))
        self.assertTrue(torch.equal(
            models[0].conv2.bias,
            torch.tensor([2.0, 3.0]),
        ))
        self.assertTrue(torch.equal(
            models[0].heads[0].bias,
            torch.tensor([4.0]),
        ))
        self.assertTrue(torch.equal(
            models[0].conv2.bias,
            models[1].conv2.bias,
        ))

    def test_prediction_collection_runs_without_gradients(self):
        model = DecoupledCNN(n_ch=1, filters_per_channel=1)
        loader = DataLoader(
            TensorDataset(
                torch.randn(2, 1, 32, 10),
                torch.tensor([[0.0], [1.0]]),
            ),
            batch_size=2,
        )

        scores, votes, labels, loss = _collect_predictions(
            [model],
            loader,
            "cpu",
            torch.nn.BCEWithLogitsLoss(),
        )

        self.assertEqual(scores.shape, (2, 1))
        self.assertEqual(votes.shape, (2, 1))
        self.assertEqual(labels.shape, (2, 1))
        self.assertIsNotNone(loss)


if __name__ == "__main__":
    unittest.main()
