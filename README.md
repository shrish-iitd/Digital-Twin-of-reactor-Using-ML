# CSTR Digital Twin

Mechanistic + ML surrogate model of a non-isothermal Continuous Stirred Tank Reactor (CSTR) with a live Streamlit dashboard for comparing ODE integration against PyTorch neural networks under changing operating conditions.

## Background

Solving stiff nonlinear reactor ODEs repeatedly for real-time monitoring or model predictive control can become a bottleneck. In this project, I implemented a first-principles CSTR simulator using `scipy.integrate.solve_ivp` and trained two PyTorch surrogate models (a Feedforward Neural Network and an LSTM) to predict concentration ($C_A$) and temperature ($T$) trajectories directly from current states and manipulated inputs.

### Governing Equations

For an irreversible exothermic reaction $A \rightarrow B$ in a jacket-cooled CSTR:

$$\frac{dC_A}{dt} = \frac{F}{V}(C_{A0} - C_A) - k(T)C_A$$

$$\frac{dT}{dt} = \frac{F}{V}(T_0 - T) + \frac{-\Delta H_r}{\rho C_p}k(T)C_A - \frac{UA}{\rho C_p V}(T - T_c)$$

$$k(T) = k_0 \exp\left(-\frac{E_a}{R T}\right)$$

Reactor parameters follow the standard benchmark values from Seborg, Edgar, Mellichamp & Doyle (nominal steady state at $C_A = 0.5\ \text{mol/L}$, $T = 350\ \text{K}$):

| Parameter | Symbol | Value |
| :--- | :---: | :--- |
| Reactor volume | $V$ | $100\ \text{L}$ |
| Fluid density | $\rho$ | $1000\ \text{g/L}$ |
| Heat capacity | $C_p$ | $0.239\ \text{J/(g}\cdot\text{K)}$ |
| Heat of reaction | $\Delta H_r$ | $-5.0 \times 10^4\ \text{J/mol}$ |
| Activation energy / $R$ | $E_a / R$ | $8750\ \text{K}$ |
| Pre-exponential factor | $k_0$ | $7.2 \times 10^{10}\ \text{min}^{-1}$ |
| Heat transfer coeff. $\times$ area | $UA$ | $5.0 \times 10^4\ \text{J/(min}\cdot\text{K)}$ |

## Files

- `cstr_model.py` — Mechanistic CSTR ODEs (`solve_ivp` with BDF) and synthetic trajectory generator (step, ramp, and sinusoidal input profiles).
- `ml_models.py` — PyTorch `ReactorMLP` and `ReactorLSTM` residual state-space models.
- `train_and_eval.py` — Training loop (multi-step rollout + 1-step loss), closed-loop test evaluation, and plot generation.
- `app.py` — Real-time Streamlit dashboard for stepping the reactor and perturbing $F$, $C_{A0}$, $T_0$, and $T_c$.
- `test_cstr.py` — Unit tests for steady-state equilibrium, thermal response, and model rollout shapes.

## Results

Evaluated in closed-loop (autoregressive rollout over 200 steps, $\Delta t = 0.05\ \text{min}$) on 40 unseen test trajectories:

| Model | $C_A$ RMSE (mol/L) | $C_A$ $R^2$ | $T$ RMSE (K) | $T$ $R^2$ | Runtime vs. SciPy ODE |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **PyTorch MLP** | 0.0436 | 0.9856 | 6.69 | 0.9731 | ~196x faster |
| **PyTorch LSTM** | 0.0507 | 0.9806 | 7.39 | 0.9671 | ~103x faster |

![Mechanistic ODE vs PyTorch LSTM & MLP](artifacts/plots/comparison_trajectory.png)

*Notes:* Both models track periodic and step disturbances closely, with most of the remaining error concentrated around sharp thermal runaway transitions near the unstable steady state ($350\ \text{K}$).

## Setup & Usage

```bash
pip install -r requirements.txt

# Run unit tests
python -m unittest test_cstr.py -v

# Evaluate saved checkpoints and regenerate plots (drop --eval-only to retrain from scratch)
python train_and_eval.py --eval-only

# Start the live virtual reactor dashboard
streamlit run app.py
```
