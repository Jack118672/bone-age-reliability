"""CPU execution checks using synthetic tensors only, with no weight downloads.

Set REQUIRE_NEURAL_TESTS=1 in CI so missing neural dependencies fail collection
instead of turning this coverage into a skipped test.
"""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import tempfile
import unittest


MISSING_DEPENDENCIES = [
    name for name in ("torch", "torchvision")
    if importlib.util.find_spec(name) is None
]
if MISSING_DEPENDENCIES and os.environ.get("REQUIRE_NEURAL_TESTS") == "1":
    raise RuntimeError(
        "Required neural smoke dependencies are missing: "
        + ", ".join(MISSING_DEPENDENCIES)
    )


@unittest.skipIf(
    bool(MISSING_DEPENDENCIES),
    "Neural execution unavailable; missing " + ", ".join(MISSING_DEPENDENCIES),
)
class NeuralSmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        import torchvision
        from research import model_factory

        # An installed but incompatible torch/torchvision pair must fail here.
        cls.torch = torch
        cls.vision = torchvision
        cls.model_factory = staticmethod(model_factory)
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        cls.torch.set_num_threads(cls.previous_threads)

    def test_cpu_optimizer_step_and_checkpoint_roundtrip(self):
        torch = self.torch
        for use_sex in (True, False):
            with self.subTest(use_sex=use_sex):
                torch.manual_seed(1701)
                # pretrained=False is deliberate: CI never downloads model weights.
                model = self.model_factory(torch, self.vision, use_sex, False).cpu()
                model.train()
                images = torch.randn(2, 3, 64, 64)
                sexes = torch.tensor([0.0, 1.0])
                normalized_targets = torch.tensor([-0.2, 0.3])
                optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
                old_head = model.head[-1].weight.detach().clone()

                predictions = model(images, sexes)
                self.assertEqual(tuple(predictions.shape), (2,))
                loss = torch.nn.SmoothL1Loss()(predictions, normalized_targets)
                self.assertTrue(torch.isfinite(loss).item())
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                self.assertIsNotNone(model.cnn.conv1.weight.grad)
                self.assertTrue(torch.isfinite(model.cnn.conv1.weight.grad).all().item())
                optimizer.step()
                self.assertFalse(torch.equal(old_head, model.head[-1].weight.detach()))

                model.eval()
                with torch.no_grad():
                    before_save = model(images, sexes)
                self.assertTrue(torch.isfinite(before_save).all().item())
                metadata = {
                    "use_sex": use_sex, "size": 64, "seed": 1701,
                    "mean": 100.0, "std": 30.0,
                    "manifest_sha256": "synthetic-fixture-only",
                    "baseline_median": 100.0,
                    "baseline_sex_median": {"0": 90.0, "1": 110.0},
                    "config": {"random_init": True, "device": "cpu"},
                }
                with tempfile.TemporaryDirectory(prefix="bone-neural-smoke-") as folder:
                    path = Path(folder) / "synthetic_checkpoint.pt"
                    torch.save({"state_dict": model.state_dict(), "metadata": metadata}, path)
                    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
                    restored = self.model_factory(
                        torch, self.vision, checkpoint["metadata"]["use_sex"], False
                    ).cpu()
                    restored.load_state_dict(checkpoint["state_dict"])
                    restored.eval()
                    with torch.no_grad():
                        after_load = restored(images, sexes)
                    torch.testing.assert_close(after_load, before_save, rtol=0, atol=0)
                    self.assertEqual(checkpoint["metadata"], metadata)


if __name__ == "__main__":
    unittest.main(verbosity=2)
