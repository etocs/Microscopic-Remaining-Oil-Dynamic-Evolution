import unittest

import numpy as np
import torch

from microscopic_remaining_oil_dynamic_evolution.model import FusionModel, PhysicalConstraintLoss
from microscopic_remaining_oil_dynamic_evolution.preprocessing import (
    dynamic_time_series_preprocess, pair_modalities, static_image_preprocess,
)


class BatchAndScalingTest(unittest.TestCase):
    def test_mixed_shapes_keep_samples_independent(self):
        model = FusionModel(physics_weight=1.0).eval()
        k = torch.tensor([1.0, 3.0], requires_grad=True)
        mu = torch.tensor(2.0)
        gradient = torch.tensor([[4.0], [6.0]])
        pred = model(torch.zeros(2, 1, 8, 8, 8), torch.zeros(2, 3, 5), k, mu, gradient)
        self.assertEqual(pred["velocity"].shape, (2, 1))
        expected = k[:, None] * gradient / (mu + 1e-6)
        self.assertTrue(torch.allclose(pred["velocity"], expected))
        loss = PhysicalConstraintLoss()(pred, {"velocity": expected.detach().flatten()},
                                        k, mu, gradient)
        self.assertAlmostEqual(loss.item(), 0.0)
        pred["velocity"][0].backward()
        self.assertEqual(k.grad[1].item(), 0.0)

    def test_invalid_batch_raises(self):
        with self.assertRaises(ValueError):
            FusionModel._darcy_velocity(torch.ones(2), torch.ones(3), torch.tensor(1.0))

    def test_frozen_training_bounds_include_out_of_range_values(self):
        x = [[1, 2], [np.nan, 2], [5, 3]]
        scaled = dynamic_time_series_preprocess(x, 3, feature_bounds=([1, 2], [3, 2]))
        np.testing.assert_allclose(scaled.numpy(), [[0, 0], [1, 0], [2, 1]])

    def test_malformed_sequences_and_ranges_are_rejected(self):
        for values in ([], [[np.nan]], [[np.inf]]):
            with self.assertRaises(ValueError):
                dynamic_time_series_preprocess(values)
        with self.assertRaises(ValueError):
            dynamic_time_series_preprocess([[1]], feature_bounds=([4], [2]))
        with self.assertRaises(ValueError):
            pair_modalities([1], [2], np.array([[np.nan]]))

    def test_one_voxel_is_finite(self):
        self.assertEqual(static_image_preprocess(np.ones((1, 1, 1)), (1, 1, 1)).item(), 0)
