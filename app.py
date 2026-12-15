"""Streamlit dashboard for real-time CSTR simulation and ML comparison."""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch

from cstr_model import CSTRModel
from ml_models import ReactorLSTM, ReactorMLP

ARTIFACTS_DIR = Path(__file__).parent / "artifacts"
DT = 0.05

st.set_page_config(page_title="CSTR Digital Twin", layout="wide")


@st.cache_resource
def load_models():
    cstr = CSTRModel()
    mlp, lstm = None, None
    if (ARTIFACTS_DIR / "mlp_surrogate.pt").exists() and (ARTIFACTS_DIR / "lstm_surrogate.pt").exists():
        m_ckpt = torch.load(ARTIFACTS_DIR / "mlp_surrogate.pt", map_location="cpu", weights_only=True)
        mlp = ReactorMLP(**m_ckpt["config"])
        mlp.load_state_dict(m_ckpt["state_dict"])
        mlp.eval()

        l_ckpt = torch.load(ARTIFACTS_DIR / "lstm_surrogate.pt", map_location="cpu", weights_only=True)
        lstm = ReactorLSTM(**l_ckpt["config"])
        lstm.load_state_dict(l_ckpt["state_dict"])
        lstm.eval()

    summary = None
    if (ARTIFACTS_DIR / "summary.json").exists():
        summary = json.loads((ARTIFACTS_DIR / "summary.json").read_text(encoding="utf-8"))
    return cstr, mlp, lstm, summary


def init_state(lstm):
    st.session_state.t = [0.0]
    st.session_state.mech_ca, st.session_state.mech_T = [0.5], [350.0]
    st.session_state.lstm_ca, st.session_state.lstm_T = [0.5], [350.0]
    st.session_state.mlp_ca, st.session_state.mlp_T = [0.5], [350.0]
    st.session_state.lstm_hidden = lstm.init_hidden(1) if lstm is not None else None
    st.session_state.running = False


def step_simulation(cstr, mlp, lstm, u):
    mech_next = cstr.step(np.array([st.session_state.mech_ca[-1], st.session_state.mech_T[-1]]), u, dt=DT)

    with torch.no_grad():
        u_t = torch.tensor(u, dtype=torch.float32)
        if mlp is not None:
            s_mlp = torch.tensor([st.session_state.mlp_ca[-1], st.session_state.mlp_T[-1]], dtype=torch.float32)
            mlp_next = mlp.step(s_mlp, u_t).numpy()
        else:
            mlp_next = mech_next

        if lstm is not None:
            s_lstm = torch.tensor([st.session_state.lstm_ca[-1], st.session_state.lstm_T[-1]], dtype=torch.float32)
            lstm_next, st.session_state.lstm_hidden = lstm.step(s_lstm, u_t, st.session_state.lstm_hidden)
            lstm_next = lstm_next.numpy()
        else:
            lstm_next = mech_next

    st.session_state.t.append(round(st.session_state.t[-1] + DT, 3))
    st.session_state.mech_ca.append(float(mech_next[0]))
    st.session_state.mech_T.append(float(mech_next[1]))
    st.session_state.mlp_ca.append(float(mlp_next[0]))
    st.session_state.mlp_T.append(float(mlp_next[1]))
    st.session_state.lstm_ca.append(float(lstm_next[0]))
    st.session_state.lstm_T.append(float(lstm_next[1]))


cstr, mlp, lstm, summary = load_models()
if "t" not in st.session_state:
    init_state(lstm)

st.title("CSTR Virtual Reactor Dashboard")
st.caption("Live comparison: SciPy mass & energy balance ODEs vs. PyTorch LSTM and MLP models")

with st.sidebar:
    st.header("Operating Inputs")
    preset = st.selectbox("Preset", ["Custom", "Nominal (350 K)", "Thermal Surge (Tc=307 K)", "Cooling Quench (Tc=286 K)"])
    defaults = {
        "Nominal (350 K)": (100.0, 1.0, 350.0, 300.0),
        "Thermal Surge (Tc=307 K)": (100.0, 1.0, 350.0, 307.0),
        "Cooling Quench (Tc=286 K)": (100.0, 1.0, 340.0, 286.0),
    }.get(preset, (100.0, 1.0, 350.0, 300.0))

    F = st.slider("Feed Flow F [L/min]", 60.0, 140.0, defaults[0], 1.0)
    CA0 = st.slider("Inlet Conc. CA0 [mol/L]", 0.6, 1.4, defaults[1], 0.02)
    T0 = st.slider("Feed Temp T0 [K]", 325.0, 375.0, defaults[2], 0.5)
    Tc = st.slider("Coolant Temp Tc [K]", 280.0, 315.0, defaults[3], 0.5)

    col_a, col_b = st.columns(2)
    if col_a.button("Start / Pause", use_container_width=True):
        st.session_state.running = not st.session_state.running
    if col_b.button("Step +1", use_container_width=True):
        step_simulation(cstr, mlp, lstm, np.array([F, CA0, T0, Tc], dtype=np.float64))

    col_c, col_d = st.columns(2)
    if col_c.button("Sync ML Twins", use_container_width=True):
        st.session_state.mlp_ca[-1] = st.session_state.mech_ca[-1]
        st.session_state.mlp_T[-1] = st.session_state.mech_T[-1]
        st.session_state.lstm_ca[-1] = st.session_state.mech_ca[-1]
        st.session_state.lstm_T[-1] = st.session_state.mech_T[-1]
        st.session_state.lstm_hidden = lstm.init_hidden(1) if lstm is not None else None
    if col_d.button("Reset", use_container_width=True):
        init_state(lstm)

k1, k2, k3, k4 = st.columns(4)
conv = max(0.0, (1.0 - st.session_state.mech_ca[-1] / max(CA0, 1e-6)) * 100.0)
k1.metric("Mechanistic ODE", f"{st.session_state.mech_ca[-1]:.3f} mol/L | {st.session_state.mech_T[-1]:.1f} K", f"Conversion: {conv:.1f}%")
k2.metric("PyTorch LSTM", f"{st.session_state.lstm_ca[-1]:.3f} mol/L | {st.session_state.lstm_T[-1]:.1f} K", f"Error: {st.session_state.lstm_T[-1] - st.session_state.mech_T[-1]:+.2f} K")
k3.metric("PyTorch MLP", f"{st.session_state.mlp_ca[-1]:.3f} mol/L | {st.session_state.mlp_T[-1]:.1f} K", f"Error: {st.session_state.mlp_T[-1] - st.session_state.mech_T[-1]:+.2f} K")
if summary:
    k4.metric("Offline Test R2 (T)", f"MLP {summary['mlp']['T']['r2']:.3f} | LSTM {summary['lstm']['T']['r2']:.3f}", f"{summary['timing_seconds']['mlp_speedup_vs_ode']:.0f}x ODE speedup")
else:
    k4.metric("Sim Time", f"{st.session_state.t[-1]:.2f} min", f"{len(st.session_state.t) - 1} steps")

ca_df = pd.DataFrame({
    "Time [min]": st.session_state.t,
    "Mechanistic ODE": st.session_state.mech_ca,
    "PyTorch LSTM": st.session_state.lstm_ca,
    "PyTorch MLP": st.session_state.mlp_ca,
}).set_index("Time [min]")

temp_df = pd.DataFrame({
    "Time [min]": st.session_state.t,
    "Mechanistic ODE": st.session_state.mech_T,
    "PyTorch LSTM": st.session_state.lstm_T,
    "PyTorch MLP": st.session_state.mlp_T,
}).set_index("Time [min]")

c1, c2 = st.columns(2)
with c1:
    st.subheader("Concentration CA(t) [mol/L]")
    st.line_chart(ca_df)
with c2:
    st.subheader("Temperature T(t) [K]")
    st.line_chart(temp_df)

if st.session_state.running:
    step_simulation(cstr, mlp, lstm, np.array([F, CA0, T0, Tc], dtype=np.float64))
    time.sleep(0.12)
    st.rerun()
