import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from experiment import Exp
from manuscript import stage_cluster_recordings
from manuscript_report import summarize
from models.MLPHAR import linearkan
from models.kan import EfficientKANLinear
from models.mlphar_reference import MLPHARClassifier
from utils import EarlyStopping


class ExperimentRegressions(unittest.TestCase):
    def test_reference_hybrid_keeps_original_mixer_and_segment_geometry(self):
        torch.manual_seed(1)
        baseline = MLPHARClassifier(3, 12, 99)
        torch.manual_seed(1)
        hybrid = MLPHARClassifier(3, 12, 99, embedding="efficientkan", classifier="larctankan")
        self.assertEqual(len(hybrid.model.mixer_layer), 2)
        self.assertEqual(hybrid.model.fft_embedding_block.segment_length, 16)
        self.assertEqual(hybrid.model.fft_embedding_block.overlap_ratio, 0.5)
        for name, value in baseline.model.mixer_layer.state_dict().items():
            torch.testing.assert_close(value, hybrid.model.mixer_layer.state_dict()[name], rtol=0, atol=0)
        self.assertIsNone(hybrid.model.fft_embedding_block.temporal_weight)
        self.assertEqual(len(hybrid.model.fft_embedding_block.temporal_kan.layers), 3)
        self.assertEqual(hybrid(torch.zeros(2, 1, 99, 3)).shape, (2, 12))

    def test_fold_cross_entropy_uses_training_class_frequencies(self):
        exp = Exp.__new__(Exp)
        exp.args = SimpleNamespace(class_weighting="inverse_frequency", num_classes=3)
        exp.device = torch.device("cpu")
        loader = SimpleNamespace(dataset=SimpleNamespace(class_counts={0: 12, 1: 4}))
        criterion = exp._fold_cross_entropy(loader)
        torch.testing.assert_close(criterion.weight, torch.tensor([2 / 3, 2., 1.]))
        self.assertTrue(torch.isfinite(criterion(torch.zeros(1, 3), torch.tensor([2]))))
        exp.args.class_weighting = "none"
        self.assertIsNone(exp._fold_cross_entropy(loader).weight)

    def test_validation_loss_weights_each_sample_equally(self):
        exp = Exp.__new__(Exp)
        exp.args = SimpleNamespace(model_type="mlphar", output_attention=False)
        exp.device = torch.device("cpu")
        logits = torch.tensor([[10., 0.], [10., 0.], [0., 10.]])
        targets = torch.zeros(3, dtype=torch.long)
        loader = DataLoader(TensorDataset(logits, targets, targets), batch_size=2)
        criterion = nn.CrossEntropyLoss()
        model = nn.Identity().eval()
        loss, *_ = exp.validation(model, loader, criterion)
        self.assertAlmostEqual(loss, criterion(logits, targets).item(), places=6)
        self.assertFalse(model.training)

    def test_manuscript_macro_f1_includes_configured_classes(self):
        exp = Exp.__new__(Exp)
        exp.args = SimpleNamespace(
            model_type="mlphar", output_attention=False, manuscript_profile="acc", num_classes=2,
        )
        exp.device = torch.device("cpu")
        logits = torch.tensor([[2., 0.], [2., 0.]])
        targets = torch.zeros(2, dtype=torch.long)
        loader = DataLoader(TensorDataset(logits, targets, targets))
        _, accuracy, _, macro_f1, _ = exp.validation(nn.Identity(), loader, nn.CrossEntropyLoss())
        self.assertEqual(accuracy, 1.)
        self.assertEqual(macro_f1, .5)

    def test_staging_recovers_interrupted_symlink_setup(self):
        with TemporaryDirectory() as output:
            root = Path(output)
            originals = root / "raw" / "Daphnet_Dataset" / "dataset"
            originals.mkdir(parents=True)
            for name in ("source_a.txt", "source_b.txt"):
                (originals / name).touch()
            cache = root / "cache"
            target = cache / "dataset_fog_release" / "dataset"
            target.mkdir(parents=True)
            (target / "source_a.txt").symlink_to(originals / "source_a.txt")
            stage_cluster_recordings("dg", root / "raw", cache)
            self.assertTrue((target / "source_b.txt").is_symlink())

    def test_early_stopping_counts_ties_and_nonfinite_losses(self):
        with TemporaryDirectory() as output:
            stopping = EarlyStopping(patience=2)
            model = nn.Linear(1, 1)
            stopping(1., model, output)
            checkpoint = Path(output) / "best_vali.pth"
            saved = checkpoint.read_bytes()
            stopping(1., model, output)
            stopping(float("nan"), model, output)
            self.assertTrue(stopping.early_stop)
            self.assertEqual(stopping.val_loss_min, 1.)
            self.assertEqual(checkpoint.read_bytes(), saved)

    def test_report_rejects_different_split_assignments(self):
        with TemporaryDirectory() as output:
            root = Path(output)
            for seed in (1, 2):
                directory = root / str(seed)
                directory.mkdir()
                (directory / "case.json").write_text(json.dumps({
                    "case": {"dataset": "dg", "seed": seed},
                    "studies": ["placement"],
                }))
                (directory / "replication_metrics.json").write_text(json.dumps({
                    "classes": ["walking", "freezing"],
                    "split_fingerprints": {"subject_0": str(seed)},
                    "folds": [{"split": "subject_0", "f1_macro": .5}],
                }))
            with self.assertRaisesRegex(ValueError, "incompatible"):
                summarize([root])

    def test_kan_projection_matches_token_loop_and_preserves_dtype(self):
        layer = linearkan(4, 5, "efficientkan").double()
        inputs = torch.randn(4, 2, 3, 4, dtype=torch.float64, requires_grad=True)
        reference = torch.stack([layer.linear(token) for token in inputs.flatten(1, 2).unbind(1)], dim=1)
        reference = reference.reshape(4, 2, 3, 5)
        actual = layer(inputs)
        torch.testing.assert_close(actual, reference)
        torch.testing.assert_close(torch.autograd.grad(actual.sum(), inputs)[0],
                                   torch.autograd.grad(reference.sum(), inputs)[0])

    def test_zero_spline_weights_have_finite_regularization_gradient(self):
        layer = EfficientKANLinear(2, 2)
        with torch.no_grad():
            layer.spline_weight.zero_()
        loss = layer.regularization_loss()
        self.assertEqual(loss.item(), 0.)
        loss.backward()
        self.assertTrue(layer.spline_weight.grad.isfinite().all())


if __name__ == "__main__":
    unittest.main()
