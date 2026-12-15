"""Train PyTorch MLP & LSTM models and compare them against the mechanistic CSTR ODE."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from cstr_model import CSTRModel, generate_trajectories
from ml_models import BaseSurrogate, ReactorLSTM, ReactorMLP

ARTIFACTS_DIR = Path("artifacts")


def compute_stats(states: np.ndarray, inputs: np.ndarray) -> dict[str, np.ndarray]:
    curr = states[:, :-1, :].reshape(-1, 2)
    nxt = states[:, 1:, :].reshape(-1, 2)
    deltas = nxt - curr
    u_flat = inputs.reshape(-1, 4)
    return {
        "state_mean": curr.mean(axis=0),
        "state_std": np.maximum(curr.std(axis=0), 1e-6),
        "input_mean": u_flat.mean(axis=0),
        "input_std": np.maximum(u_flat.std(axis=0), 1e-6),
        "delta_mean": deltas.mean(axis=0),
        "delta_std": np.maximum(deltas.std(axis=0), 1e-6),
    }


def make_windows(states: np.ndarray, inputs: np.ndarray, win_len: int, stride: int) -> tuple[torch.Tensor, torch.Tensor]:
    s_list, u_list = [], []
    n_steps = inputs.shape[1]
    for ep in range(len(states)):
        for start in range(0, n_steps - win_len + 1, stride):
            s_list.append(states[ep, start : start + win_len + 1])
            u_list.append(inputs[ep, start : start + win_len])
    return torch.tensor(np.array(s_list), dtype=torch.float32), torch.tensor(np.array(u_list), dtype=torch.float32)


def rollout_loss(model: BaseSurrogate, s_win: torch.Tensor, u_win: torch.Tensor, tf_ratio: float = 0.0) -> torch.Tensor:
    y0 = s_win[:, 0, :]
    true_delta = s_win[:, 1:, :] - s_win[:, :-1, :]

    if isinstance(model, ReactorLSTM):
        preds = model.rollout(y0, u_win, gt_states=s_win, teacher_forcing_ratio=tf_ratio)
        tf_preds = model.rollout(y0, u_win, gt_states=s_win, teacher_forcing_ratio=1.0)
        one_step_err = (tf_preds[:, 1:, :] - s_win[:, :-1, :]) - true_delta
    else:
        preds = model.rollout(y0, u_win)
        one_step_err = (model.step(s_win[:, :-1, :], u_win) - s_win[:, :-1, :]) - true_delta

    traj_loss = torch.mean(((preds[:, 1:, :] - s_win[:, 1:, :]) / model.state_std) ** 2)
    step_loss = torch.mean((one_step_err / model.delta_std) ** 2)
    return traj_loss + 0.5 * step_loss


def train_model(
    model: BaseSurrogate,
    tr_s: np.ndarray,
    tr_u: np.ndarray,
    va_s: np.ndarray,
    va_u: np.ndarray,
    epochs: int,
    win_len: int,
    stride: int,
    name: str,
) -> dict[str, list[float]]:
    tr_loader = DataLoader(TensorDataset(*make_windows(tr_s, tr_u, win_len, stride)), batch_size=128, shuffle=True)
    va_loader = DataLoader(TensorDataset(*make_windows(va_s, va_u, win_len, max(stride, 20))), batch_size=128)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)

    best_val, best_weights = float("inf"), None
    hist = {"train_loss": [], "val_loss": []}

    for ep in range(1, epochs + 1):
        model.train()
        tf = max(0.0, 0.4 * (1.0 - ep / max(1, int(0.6 * epochs))))
        tr_losses = []
        for sb, ub in tr_loader:
            opt.zero_grad()
            loss = rollout_loss(model, sb, ub, tf_ratio=tf)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tr_losses.append(float(loss.item()))
        sched.step()

        model.eval()
        with torch.no_grad():
            va_losses = [float(rollout_loss(model, sb, ub, tf_ratio=0.0).item()) for sb, ub in va_loader]

        tr_m, va_m = float(np.mean(tr_losses)), float(np.mean(va_losses))
        hist["train_loss"].append(tr_m)
        hist["val_loss"].append(va_m)
        if va_m < best_val:
            best_val = va_m
            best_weights = {k: v.clone() for k, v in model.state_dict().items()}
        if ep == 1 or ep % 5 == 0 or ep == epochs:
            print(f"[{name}] Epoch {ep:02d}/{epochs:02d} | train={tr_m:.4f} | val={va_m:.4f}")

    if best_weights is not None:
        model.load_state_dict(best_weights)
    return hist


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    diff = y_pred - y_true
    ss_res = float(np.sum(diff ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    return {
        "rmse": float(np.sqrt(np.mean(diff ** 2))),
        "mae": float(np.mean(np.abs(diff))),
        "r2": 1.0 - ss_res / max(ss_tot, 1e-12),
    }


def evaluate_and_plot(art_dir: Path = ARTIFACTS_DIR) -> dict:
    plots_dir = art_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    mlp_ckpt = torch.load(art_dir / "mlp_surrogate.pt", map_location="cpu", weights_only=True)
    mlp = ReactorMLP(**mlp_ckpt["config"])
    mlp.load_state_dict(mlp_ckpt["state_dict"])
    mlp.eval()

    lstm_ckpt = torch.load(art_dir / "lstm_surrogate.pt", map_location="cpu", weights_only=True)
    lstm = ReactorLSTM(**lstm_ckpt["config"])
    lstm.load_state_dict(lstm_ckpt["state_dict"])
    lstm.eval()

    test_npz = np.load(art_dir / "test_dataset.npz")
    test_s, test_u, dt = test_npz["states"], test_npz["inputs"], float(test_npz["dt"])

    y0_t = torch.tensor(test_s[:, 0, :], dtype=torch.float32)
    u_t = torch.tensor(test_u, dtype=torch.float32)
    with torch.no_grad():
        t0 = time.perf_counter()
        mlp_p = mlp.rollout(y0_t, u_t).numpy()
        mlp_time = time.perf_counter() - t0

        t0 = time.perf_counter()
        lstm_p = lstm.rollout(y0_t, u_t).numpy()
        lstm_time = time.perf_counter() - t0

    cstr = CSTRModel()
    t0 = time.perf_counter()
    for ep in range(len(test_s)):
        cstr.simulate(test_s[ep, 0], test_u[ep], dt=dt)
    ode_time = time.perf_counter() - t0

    summary = {
        "num_episodes": int(len(test_s)),
        "horizon_steps": int(test_u.shape[1]),
        "timing_seconds": {
            "mechanistic_ode": ode_time,
            "pytorch_mlp_batched": mlp_time,
            "pytorch_lstm_batched": lstm_time,
            "mlp_speedup_vs_ode": ode_time / max(mlp_time, 1e-9),
            "lstm_speedup_vs_ode": ode_time / max(lstm_time, 1e-9),
        },
        "mlp": {"CA": metrics(test_s[:, 1:, 0], mlp_p[:, 1:, 0]), "T": metrics(test_s[:, 1:, 1], mlp_p[:, 1:, 1])},
        "lstm": {"CA": metrics(test_s[:, 1:, 0], lstm_p[:, 1:, 0]), "T": metrics(test_s[:, 1:, 1], lstm_p[:, 1:, 1])},
    }

    # Plot a sinusoidal comparison scenario (ODE vs LSTM vs MLP)
    n = 240
    t_arr = np.arange(n) * dt
    u_demo = np.tile([100.0, 1.0, 350.0, 298.0], (n, 1))
    u_demo[:, 3] = 298.0 + 7.5 * np.sin(0.55 * t_arr)
    u_demo[:, 0] = 100.0 + 18.0 * np.cos(0.35 * t_arr)
    y0_demo = np.array([0.48, 351.0], dtype=np.float32)

    mech_traj = cstr.simulate(y0_demo, u_demo, dt=dt)
    with torch.no_grad():
        mlp_traj = mlp.rollout(torch.tensor(y0_demo).unsqueeze(0), torch.tensor(u_demo, dtype=torch.float32).unsqueeze(0)).squeeze(0).numpy()
        lstm_traj = lstm.rollout(torch.tensor(y0_demo).unsqueeze(0), torch.tensor(u_demo, dtype=torch.float32).unsqueeze(0)).squeeze(0).numpy()

    t_plot = np.arange(n + 1) * dt
    fig, axes = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True)
    fig.suptitle("CSTR Digital Twin: Mechanistic ODE vs PyTorch LSTM & MLP", fontweight="bold")
    for ax, idx, ylabel in [(axes[0], 0, "Concentration $C_A$ [mol/L]"), (axes[1], 1, "Reactor Temp $T$ [K]")]:
        ax.plot(t_plot, mech_traj[:, idx], "k-", lw=2.2, label="Mechanistic ODE (SciPy)")
        ax.plot(t_plot, lstm_traj[:, idx], "--", color="#2563eb", lw=1.9, label="PyTorch LSTM")
        ax.plot(t_plot, mlp_traj[:, idx], ":", color="#ea580c", lw=1.9, label="PyTorch MLP")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)
    axes[0].legend()
    axes[1].set_xlabel("Time [min]")
    fig.tight_layout()
    fig.savefig(plots_dir / "comparison_trajectory.png", dpi=150)
    plt.close(fig)

    (art_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-only", action="store_true", help="Skip training and evaluate saved checkpoints")
    parser.add_argument("--epochs", type=int, default=45)
    args = parser.parse_args()

    ARTIFACTS_DIR.mkdir(exist_ok=True)
    if not args.eval_only:
        tr_s, tr_u = generate_trajectories(240, 200, dt=0.05, seed=42)
        va_s, va_u = generate_trajectories(40, 200, dt=0.05, seed=1042)
        te_s, te_u = generate_trajectories(40, 200, dt=0.05, seed=2042)
        np.savez_compressed(ARTIFACTS_DIR / "train_dataset.npz", states=tr_s, inputs=tr_u, dt=np.float32(0.05))
        np.savez_compressed(ARTIFACTS_DIR / "val_dataset.npz", states=va_s, inputs=va_u, dt=np.float32(0.05))
        np.savez_compressed(ARTIFACTS_DIR / "test_dataset.npz", states=te_s, inputs=te_u, dt=np.float32(0.05))

        stats = compute_stats(tr_s, tr_u)
        mlp = ReactorMLP(stats=stats, hidden_dim=192, num_layers=4)
        train_model(mlp, tr_s, tr_u, va_s, va_u, epochs=args.epochs, win_len=60, stride=12, name="MLP")
        torch.save({"config": {"hidden_dim": 192, "num_layers": 4}, "state_dict": mlp.state_dict()}, ARTIFACTS_DIR / "mlp_surrogate.pt")

        lstm = ReactorLSTM(stats=stats, hidden_dim=96, num_layers=2)
        train_model(lstm, tr_s, tr_u, va_s, va_u, epochs=args.epochs, win_len=45, stride=8, name="LSTM")
        torch.save({"config": {"hidden_dim": 96, "num_layers": 2}, "state_dict": lstm.state_dict()}, ARTIFACTS_DIR / "lstm_surrogate.pt")

    print(json.dumps(evaluate_and_plot(ARTIFACTS_DIR), indent=2))


if __name__ == "__main__":
    main()
