"""Unit tests for the CSTR mechanistic model and PyTorch surrogates."""

import unittest

import numpy as np
import torch

from cstr_model import CSTRModel, generate_trajectories
from ml_models import ReactorLSTM, ReactorMLP


class TestCSTRDigitalTwin(unittest.TestCase):
    def test_nominal_steady_state(self) -> None:
        cstr = CSTRModel()
        u = np.array([100.0, 1.0, 350.0, 300.0])
        deriv = cstr.ode_rhs(0.0, np.array([0.5, 350.0]), u)
        self.assertAlmostEqual(deriv[0], 0.0, places=3)
        self.assertAlmostEqual(deriv[1], 0.0, places=1)

    def test_cooling_increase_heats_reactor(self) -> None:
        cstr = CSTRModel()
        u_hot = np.tile([100.0, 1.0, 350.0, 308.0], (60, 1))
        traj = cstr.simulate(np.array([0.5, 350.0]), u_hot, dt=0.05)
        self.assertEqual(traj.shape, (61, 2))
        self.assertGreater(traj[-1, 1], 355.0)
        self.assertLess(traj[-1, 0], 0.45)

    def test_surrogate_rollout_shapes(self) -> None:
        states, inputs = generate_trajectories(num_episodes=4, num_steps=20, dt=0.05, seed=1)
        mlp = ReactorMLP(hidden_dim=32, num_layers=2)
        lstm = ReactorLSTM(hidden_dim=32, num_layers=1)

        y0 = torch.tensor(states[:, 0, :], dtype=torch.float32)
        u_seq = torch.tensor(inputs, dtype=torch.float32)

        self.assertEqual(tuple(mlp.rollout(y0, u_seq).shape), (4, 21, 2))
        self.assertEqual(tuple(lstm.rollout(y0, u_seq).shape), (4, 21, 2))


if __name__ == "__main__":
    unittest.main()
