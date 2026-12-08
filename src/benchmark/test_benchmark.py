import json
import os
import tempfile
import unittest

import torch

from benchmark import compare, run
from benchmark.complexity import count_macs
from benchmark.models import MODEL_NAMES, build_benchmark_models


class BenchmarkModelTests(unittest.TestCase):
    def test_every_model_and_component_returns_valid_outputs(self):
        for name, model in build_benchmark_models(MODEL_NAMES).items():
            with self.subTest(model=name), torch.no_grad():
                output = model["module"](*model["inputs"](2))
                self.assertEqual(output.shape, (2, 10))
                self.assertTrue(((output >= 0) & (output <= 1)).all())
                for component in model["components"].values():
                    component["module"](*component["inputs"](2))

    def test_hook_and_operator_mac_counts_agree_for_a_linear_layer(self):
        layer = torch.nn.Linear(16, 4)
        macs, _ = count_macs(layer, (torch.randn(3, 16),))
        self.assertEqual(macs, 3 * 16 * 4)


class BenchmarkRunTests(unittest.TestCase):
    def test_cli_writes_reports_that_compare_can_merge(self):
        with tempfile.TemporaryDirectory() as directory:
            for label in ("device-a", "device-b"):
                run.main([
                    "--models", "CEL-CNN", "SpectralGNN",
                    "--batch-sizes", "1", "4",
                    "--warmup", "1",
                    "--repeats", "3",
                    "--torchscript",
                    "--power", "none",
                    "--label", label,
                    "--output-dir", directory,
                ])
            with open(os.path.join(directory, "device-a.json")) as file:
                report = json.load(file)
            components = {row["component"] for row in report["results"]}
            self.assertIn("per-SU encoder", components)
            self.assertIn("fusion centre", components)
            summary = compare.markdown_summary(
                compare.load_reports([directory]), batch_size=1
            )
            self.assertIn("device-b median ms", summary)
            self.assertIn("SpectralGNN", summary)


if __name__ == "__main__":
    unittest.main()
