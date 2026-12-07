import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from eval_table1 import BANDWIDTH, RIDGE, SCALES, baseline_predictions, evaluate
from models import build_model
from samplers import get_data_sampler
from schema import load_config
from tasks import get_task_sampler
from train import train


CONF = Path(__file__).with_name("conf")


class CheckpointOneTests(unittest.TestCase):
    def test_configs_and_seeded_uniform_sampling(self):
        release = load_config(CONF / "polynomial_regression.yaml")
        paper = load_config(CONF / "polynomial_regression_paper.yaml")
        self.assertEqual(release.training.data, "bigaussian")
        self.assertEqual(release.training.data_kwargs, {"bias1": 0.0, "bias2": 0.0, "scale1": 1.0, "scale2": 1.0})
        self.assertEqual(release.training.train_steps, 500001)
        self.assertEqual(release.model, paper.model)
        self.assertEqual(paper.training.train_steps, 500000)
        inputs = get_data_sampler(paper.training.data, 2, **paper.training.data_kwargs)
        xs = inputs.sample_xs(32, 2, n_dims_truncated=1, seeds=[1, 2])
        torch.testing.assert_close(xs, inputs.sample_xs(32, 2, n_dims_truncated=1, seeds=[1, 2]))
        self.assertTrue(torch.all(xs[..., 1] == 0))
        self.assertTrue(torch.all(xs.abs() <= 1))
        self.assertLess(float(xs.min()), 0)
        tasks = get_task_sampler(paper.training.task, 1, 2, **paper.training.task_kwargs)
        coefficients = tasks(max_dim=1, seeds=[1, 2]).coefficients
        self.assertEqual(coefficients.shape, (2, 1, 2))
        self.assertTrue(torch.all(coefficients.abs() <= 1))
        torch.testing.assert_close(coefficients, tasks(max_dim=1, seeds=[1, 2]).coefficients)

    def test_baselines_use_only_prior_observations(self):
        xs = np.array([[-0.9, 0.1, 0.2, 0.6]])
        ys = 2 * xs - 0.3
        predictions = baseline_predictions(xs, ys)
        np.testing.assert_allclose(predictions["least_squares"], ys[:, 2:], atol=1e-12)
        changed = ys.copy()
        changed[:, 2:] = 99
        modified = baseline_predictions(xs, changed)
        training_x = xs[0, :2]
        training_y = ys[0, :2]
        query = xs[0, 2]
        for method in predictions:
            self.assertAlmostEqual(predictions[method][0, 0], modified[method][0, 0])
        polynomial = 1 + np.outer(training_x, training_x)
        poly_expected = (1 + query * training_x) @ np.linalg.solve(polynomial + RIDGE * np.eye(2), training_y)
        radial = np.exp(-0.5 * ((training_x[:, None] - training_x) / BANDWIDTH) ** 2)
        weights = np.exp(-0.5 * ((query - training_x) / BANDWIDTH) ** 2)
        self.assertAlmostEqual(predictions["krr_poly"][0, 0], poly_expected)
        self.assertAlmostEqual(predictions["krr_rbf"][0, 0], weights @ np.linalg.solve(radial + RIDGE * np.eye(2), training_y))
        self.assertAlmostEqual(predictions["nw_rbf"][0, 0], weights @ training_y / weights.sum())

    def test_paired_scaling_and_eval_batch_bound(self):
        def zero_model(inputs, labels):
            self.assertLessEqual(len(inputs), 2)
            return torch.zeros_like(labels)

        report = evaluate(zero_model, torch.device("cpu"), [42, 123], 2, 3, 5, 2)
        self.assertEqual(tuple(report["summary"]), SCALES)
        for method, result in report["summary"][1].items():
            self.assertAlmostEqual(report["summary"][10][method]["mean"], result["mean"] * 100)

    def test_deadline_saves_off_schedule_and_resume_matches(self):
        args = load_config(CONF / "ckpt1_smoke.yaml")
        args.training.train_steps = 4
        device = torch.device("cpu")
        with TemporaryDirectory() as output:
            args.out_dir = output
            path = Path(output) / "state.pt"
            torch.manual_seed(42)
            with patch("train.monotonic", side_effect=[0.0, 0.0, 2.0]):
                self.assertTrue(train(build_model(args.model), args, device, stop_at=1.0))
            self.assertFalse(path.with_suffix(".pt.tmp").exists())
            checkpoint = torch.load(path, map_location=device, weights_only=True)
            self.assertEqual(checkpoint["train_step"], 1)

            self.assertFalse(train(build_model(args.model), args, device, resume_path=path))
            resumed = torch.load(path, map_location=device, weights_only=True)
            torch.manual_seed(42)
            self.assertFalse(train(build_model(args.model), args, device))
            continuous = torch.load(path, map_location=device, weights_only=True)
            self.assertEqual(resumed["train_step"], 3)
            for key in ("model_state_dict", "optimizer_state_dict"):
                torch.testing.assert_close(resumed[key], continuous[key], rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
