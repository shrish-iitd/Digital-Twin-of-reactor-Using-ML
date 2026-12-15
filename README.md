# Digital Twin of a Chemical Reactor (CSTR)

A clean, end-to-end Python project that builds a **Digital Twin of a Continuous Stirred Tank Reactor (CSTR)** by pairing a first-principles ODE simulator (`SciPy`) with data-driven neural surrogates (`PyTorch` Neural Network & LSTM) and a real-time virtual reactor dashboard (`Streamlit`).

## 1. Governing Equations (Mechanistic Model)

For an exothermic, irreversible first-order reaction $A \to B$ in a jacket-cooled CSTR:

$$\frac{dC_A}{dt} = \frac{F}{V}(C_{A0} - C_A) - k(T)C_A$$

$$\frac{dT}{dt} = \frac{F}{V}(T_0 - T) + \frac{(-\Delta H_r)}{\rho C_p}k(T)C_A - \frac{UA}{\rho C_p V}(T - T_c)$$

with Arrhenius kinetics $k(T) = k_0 \exp\left(-\frac{E_a}{RT}\right)$.

## 2. Project Structure

```text
cstr-digital-twin/
├── cstr_model.py       # Mass & energy balance ODEs (SciPy solve_ivp) + trajectory generator
├── ml_models.py        # PyTorch Feedforward Neural Network (ReactorMLP) & ReactorLSTM
├── train_and_eval.py   # Trains both models, compares against ODE, generates plots
├── app.py              # Real-time Streamlit virtual reactor dashboard
├── test_cstr.py        # Unit tests
├── artifacts/          # Saved weights (.pt), summary.json, and comparison plots (.png)
└── requirements.txt
```

## 3. Closed-Loop Comparison Results (40 Unseen Test Trajectories, 200 Steps)

| Model | $C_A$ RMSE [mol/L] | $C_A$ $R^2$ | $T$ RMSE [K] | $T$ $R^2$ | Speedup vs. SciPy ODE |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **PyTorch MLP (Neural Net)** | 0.0436 | 0.9856 | 6.69 | 0.9731 | ~196x |
| **PyTorch LSTM** | 0.0507 | 0.9806 | 7.39 | 0.9671 | ~103x |

![Mechanistic ODE vs PyTorch LSTM & MLP](artifacts/plots/comparison_trajectory.png)

## 4. How to Run

```powershell
# Run unit tests
.\.venv\Scripts\python.exe -m unittest test_cstr.py -v

# Evaluate saved models & generate comparison plot (or omit --eval-only to retrain)
.\.venv\Scripts\python.exe train_and_eval.py --eval-only

# Launch the real-time virtual reactor dashboard
.\.venv\Scripts\python.exe -m streamlit run app.py
```

## 5. CV Bullet Points (Ready to Use)

- **Built a CSTR Digital Twin in Python (`SciPy`, `NumPy`)** by solving coupled non-isothermal mass and energy balance ODEs across varying feed flow, concentration, and coolant temperature conditions.
- **Trained `PyTorch` MLP and LSTM surrogate models** on 240 simulated reactor trajectories to predict closed-loop concentration ($R^2 = 0.986$) and temperature ($R^2 = 0.973$) dynamics up to **~200x faster** than numerical ODE integration.
- **Developed a real-time `Streamlit` virtual reactor dashboard** allowing live adjustment of operating conditions ($F, C_{A0}, T_0, T_c$) with synchronized comparisons between the mechanistic ODE and ML predictions.
