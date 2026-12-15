"""PyTorch Neural Network (MLP) and LSTM surrogate models for the CSTR."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


class BaseSurrogate(nn.Module):
    """Stores feature normalization buffers and applies residual state updates."""

    def __init__(self, stats: dict[str, np.ndarray] | None = None) -> None:
        super().__init__()
        self.register_buffer("state_mean", torch.as_tensor(stats["state_mean"] if stats else np.zeros(2), dtype=torch.float32))
        self.register_buffer("state_std", torch.as_tensor(stats["state_std"] if stats else np.ones(2), dtype=torch.float32))
        self.register_buffer("input_mean", torch.as_tensor(stats["input_mean"] if stats else np.zeros(4), dtype=torch.float32))
        self.register_buffer("input_std", torch.as_tensor(stats["input_std"] if stats else np.ones(4), dtype=torch.float32))
        self.register_buffer("delta_mean", torch.as_tensor(stats["delta_mean"] if stats else np.zeros(2), dtype=torch.float32))
        self.register_buffer("delta_std", torch.as_tensor(stats["delta_std"] if stats else np.ones(2), dtype=torch.float32))

    def normalize(self, state: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        s_norm = (state - self.state_mean) / self.state_std
        u_norm = (u - self.input_mean) / self.input_std
        return torch.cat([s_norm, u_norm], dim=-1)

    def apply_delta(self, state: torch.Tensor, delta_norm: torch.Tensor) -> torch.Tensor:
        next_state = state + (delta_norm * self.delta_std + self.delta_mean)
        ca = torch.clamp(next_state[..., 0:1], min=0.0, max=2.5)
        temp = torch.clamp(next_state[..., 1:2], min=150.0, max=900.0)
        return torch.cat([ca, temp], dim=-1)


class ReactorMLP(BaseSurrogate):
    """Feedforward Neural Network predicting next reactor state x_{t+1}."""

    def __init__(self, stats: dict[str, np.ndarray] | None = None, hidden_dim: int = 192, num_layers: int = 4) -> None:
        super().__init__(stats)
        layers: list[nn.Module] = []
        in_dim = 6  # [CA, T, F, CA0, T0, Tc]
        for _ in range(num_layers):
            layers.extend([nn.Linear(in_dim, hidden_dim), nn.SiLU()])
            in_dim = hidden_dim
        layers.append(nn.Linear(hidden_dim, 2))
        self.net = nn.Sequential(*layers)

    def step(self, state: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        delta_norm = self.net(self.normalize(state, u))
        return self.apply_delta(state, delta_norm)

    def rollout(self, initial_state: torch.Tensor, u_seq: torch.Tensor) -> torch.Tensor:
        preds = [initial_state]
        curr = initial_state
        for t in range(u_seq.shape[1]):
            curr = self.step(curr, u_seq[:, t, :])
            preds.append(curr)
        return torch.stack(preds, dim=1)


class ReactorLSTM(BaseSurrogate):
    """LSTM network capturing temporal reactor dynamics."""

    def __init__(self, stats: dict[str, np.ndarray] | None = None, hidden_dim: int = 96, num_layers: int = 2) -> None:
        super().__init__(stats)
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.lstm = nn.LSTM(input_size=6, hidden_size=hidden_dim, num_layers=num_layers, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 2),
        )

    def init_hidden(self, batch_size: int, device: torch.device | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        dev = device or self.state_mean.device
        return (
            torch.zeros(self.num_layers, batch_size, self.hidden_dim, device=dev),
            torch.zeros(self.num_layers, batch_size, self.hidden_dim, device=dev),
        )

    def step(
        self,
        state: torch.Tensor,
        u: torch.Tensor,
        hidden: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        squeeze = state.ndim == 1
        s_b = state.unsqueeze(0) if squeeze else state
        u_b = u.unsqueeze(0) if squeeze else u
        if hidden is None:
            hidden = self.init_hidden(s_b.shape[0], s_b.device)

        feats = self.normalize(s_b, u_b).unsqueeze(1)
        out, next_hidden = self.lstm(feats, hidden)
        next_state = self.apply_delta(s_b, self.head(out[:, -1, :]))
        return (next_state.squeeze(0) if squeeze else next_state), next_hidden

    def rollout(
        self,
        initial_state: torch.Tensor,
        u_seq: torch.Tensor,
        gt_states: torch.Tensor | None = None,
        teacher_forcing_ratio: float = 0.0,
    ) -> torch.Tensor:
        batch_size, num_steps, _ = u_seq.shape
        hidden = self.init_hidden(batch_size, initial_state.device)
        preds = [initial_state]
        curr = initial_state

        for t in range(num_steps):
            if gt_states is not None and teacher_forcing_ratio > 0.0 and t > 0:
                use_gt = (torch.rand(batch_size, 1, device=curr.device) < teacher_forcing_ratio).float()
                curr_in = use_gt * gt_states[:, t, :] + (1.0 - use_gt) * curr
            else:
                curr_in = curr
            curr, hidden = self.step(curr_in, u_seq[:, t, :], hidden)
            preds.append(curr)

        return torch.stack(preds, dim=1)
