import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from eval_table1 import BANDWIDTH, METHODS, RIDGE, SCALES, baseline_predictions, evaluate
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

        report = evaluate(zero_model, torch.device("cpu"), [42, 123], 2, 3, 41, 2)
        self.assertEqual(report["sampling"], "paired")
        self.assertEqual(report["positions"], list(range(2, 41)))
        self.assertEqual(tuple(report["summary"]), SCALES)
        for method, result in report["summary"][1].items():
            self.assertAlmostEqual(report["summary"][10][method]["mean"], result["mean"] * 100)
            self.assertAlmostEqual(
                report["nmse"]["summary"][10][method]["mean"], report["nmse"]["summary"][1][method]["mean"]
            )
        for sigma in SCALES:
            self.assertAlmostEqual(report["nmse"]["summary"][sigma]["transformer"]["mean"], 1)
            for method in METHODS:
                by_position = report["per_position_mse"]["summary"][sigma][method]
                curves = [report["per_position_mse"]["per_seed"][seed][sigma][method] for seed in (42, 123)]
                self.assertEqual(len(by_position["mean"]), 39)
                np.testing.assert_allclose(by_position["mean"], np.mean(curves, axis=0))
                np.testing.assert_allclose(by_position["std"], np.std(curves, axis=0))
                self.assertAlmostEqual(report["summary"][sigma][method]["mean"], np.mean(by_position["mean"]))
                self.assertAlmostEqual(
                    report["mse_from_3"]["summary"][sigma][method]["mean"], np.mean(by_position["mean"][1:])
                )

    def test_nmse_uses_total_target_energy_from_each_slice(self):
        def misses_first_query(inputs, labels):
            predictions = labels.clone()
            predictions[:, 2] = 0
            return predictions

        device = torch.device("cpu")
        zero = evaluate(lambda inputs, labels: torch.zeros_like(labels), device, [42], 1, 3, 5, 2)
        target_energy = zero["per_position_mse"]["per_seed"][42][5]["transformer"]
        report = evaluate(misses_first_query, device, [42], 1, 3, 5, 2)
        self.assertAlmostEqual(report["nmse"]["per_seed"][42][5]["transformer"], target_energy[0] / sum(target_energy))
        self.assertAlmostEqual(report["nmse_from_3"]["per_seed"][42][5]["transformer"], 0)

        shortest = evaluate(misses_first_query, device, [42], 1, 1, 3, 1)
        for metric in ("mse_from_3", "nmse_from_3"):
            self.assertEqual(shortest[metric]["summary"][1]["transformer"], {"mean": None, "std": None})

    def test_unpaired_redraws_functions_and_prompts_reproducibly(self):
        draws = []

        def capture_draw(inputs, labels):
            draws.append((inputs[0, :, 0].clone(), labels[0].clone()))
            return torch.zeros_like(labels)

        device = torch.device("cpu")
        paired = evaluate(capture_draw, device, [42], 1, 1, 5, 1)
        paired_draws = draws.copy()
        draws.clear()
        unpaired = evaluate(capture_draw, device, [42], 1, 1, 5, 1, unpaired=True)
        self.assertEqual(unpaired["sampling"], "unpaired")
        self.assertEqual(unpaired["per_seed"][42][1], paired["per_seed"][42][1])
        x, y = draws[-1]
        paired_x, paired_y = paired_draws[-1]
        self.assertFalse(torch.equal(x, paired_x))
        slope = (y[1] - y[0]) / (x[1] - x[0])
        paired_slope = (paired_y[1] - paired_y[0]) / (paired_x[1] - paired_x[0])
        self.assertNotAlmostEqual(float(slope), float(paired_slope))
        self.assertEqual(unpaired, evaluate(capture_draw, device, [42], 1, 1, 5, 1, unpaired=True))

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
