from pathlib import Path
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings(
    "ignore",
    message=".*Falling back to prediction using DMatrix due to mismatched devices.*",
    category=UserWarning,
)

from sklearn.model_selection import KFold
from sklearn.multioutput import MultiOutputRegressor
from xgboost import XGBRegressor


# Fixed nonlinear-treatment estimation settings.
BASE_SEED = 3407
P = 100
N = 2000
ALPHA = 0.9
ACTIVE_SUPPORT = 20
N_FOLDS = 2
GRID_SIZE = 500
DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "nlinear_data"
RESULTS_DIR = Path(__file__).resolve().parents[1] / "data" / "nlinear_prediction"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

for old_output in RESULTS_DIR.glob("nlinear_*.csv"):
    old_output.unlink()

dataset_path = DATA_DIR / "nlinear_sim_n2000_p100_alpha0p9.csv"
if not dataset_path.exists():
    raise FileNotFoundError(f"Missing nonlinear dataset at {dataset_path}")

scenario = "n2000_p100_alpha0p9"
backend_name = "xgboost_gpu"
basis_order = [("deg1", 1), ("deg3", 3), ("deg5", 5)]

df = pd.read_csv(dataset_path)
n_obs = len(df)
x_cols = [column for column in df.columns if column.startswith("X")]
X = df[x_cols].to_numpy()
D = df["D"].to_numpy()
Y = df["Y"].to_numpy()
f0_D = df["f0_D"].to_numpy()
obs_id = np.arange(n_obs)

# Recompute the true nuisance functions from the realized X rows.
m_linear = sum((1.0 / j) * X[:, j - 1] for j in range(1, ACTIVE_SUPPORT + 1))
g_linear = sum(((-1.0) ** j / j) * X[:, j - 1] for j in range(1, ACTIVE_SUPPORT + 1))
m_nonlinear = (
    sum((1.0 / j) * (X[:, j - 1] ** 2 - 1.0) for j in range(1, 11))
    + sum((1.0 / j) * X[:, j - 1] * X[:, j] for j in range(11, 16))
    + sum((1.0 / j) * (np.cos(X[:, j - 1]) - np.exp(-0.5)) for j in range(16, 21))
)
g_nonlinear = (
    sum(((-1.0) ** j / j) * (X[:, j - 1] ** 2 - 1.0) for j in range(1, 11))
    + sum(((-1.0) ** j / j) * X[:, j - 1] * X[:, j] for j in range(11, 16))
    + sum(
        ((-1.0) ** j / j) * (np.cos(1.5 * X[:, j - 1]) - np.exp(-(1.5**2) / 2.0))
        for j in range(16, 21)
    )
)
m0 = ALPHA * m_linear + (1.0 - ALPHA) * m_nonlinear
g0 = ALPHA * g_linear + (1.0 - ALPHA) * g_nonlinear
l0 = np.exp(-0.5) * np.sin(m0) + 0.3 * m0 + g0

# Prepare basis features and the corresponding true conditional moments r_0(X).
z_all = np.column_stack([D, D**2, D**3, D**4, D**5])
r0_all = np.column_stack(
    [
        m0,
        m0**2 + 1.0,
        m0**3 + 3.0 * m0,
        m0**4 + 6.0 * m0**2 + 3.0,
        m0**5 + 10.0 * m0**3 + 15.0 * m0,
    ]
)

grid_low = np.quantile(D, 0.01)
grid_high = np.quantile(D, 0.99)
d_grid = np.linspace(grid_low, grid_high, GRID_SIZE)
f_true_grid = np.sin(d_grid) + 0.3 * d_grid
z_grid_all = np.column_stack([d_grid, d_grid**2, d_grid**3, d_grid**4, d_grid**5])

kfold = KFold(n_splits=N_FOLDS, shuffle=True, random_state=BASE_SEED)
prediction_rows = []
nuisance_rows = []
function_rows = []
curve_rows = []

for basis_name, basis_dim in basis_order:
    Z = z_all[:, :basis_dim]
    r0 = r0_all[:, :basis_dim]

    l_hat = np.empty(n_obs)
    r_hat = np.empty((n_obs, basis_dim))

    for fold_index, (train_idx, test_idx) in enumerate(kfold.split(X)):
        fold_seed = BASE_SEED + 100 * basis_dim + fold_index
        l_estimator = XGBRegressor(
            objective="reg:squarederror",
            n_estimators=300,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            tree_method="hist",
            device="cuda",
            random_state=fold_seed,
            n_jobs=-1,
        )
        r_base = XGBRegressor(
            objective="reg:squarederror",
            n_estimators=300,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            tree_method="hist",
            device="cuda",
            random_state=fold_seed,
            n_jobs=-1,
        )
        r_estimator = MultiOutputRegressor(r_base, n_jobs=None)

        l_estimator.fit(X[train_idx], Y[train_idx])
        r_estimator.fit(X[train_idx], Z[train_idx])

        l_hat[test_idx] = l_estimator.predict(X[test_idx])
        r_hat[test_idx] = r_estimator.predict(X[test_idx])

    y_resid = Y - l_hat
    z_resid = Z - r_hat
    beta_hat, _, _, _ = np.linalg.lstsq(z_resid, y_resid, rcond=None)
    f_hat_obs = Z @ beta_hat
    f_hat_grid = z_grid_all[:, :basis_dim] @ beta_hat

    beta_full = np.full(5, np.nan)
    beta_full[:basis_dim] = beta_hat

    r_mse_full = np.full(5, np.nan)
    r_mae_full = np.full(5, np.nan)
    r_mse_full[:basis_dim] = np.mean((r_hat - r0) ** 2, axis=0)
    r_mae_full[:basis_dim] = np.mean(np.abs(r_hat - r0), axis=0)

    nuisance_rows.append(
        {
            "scenario": scenario,
            "n": n_obs,
            "p": P,
            "alpha": ALPHA,
            "basis": basis_name,
            "basis_dim": basis_dim,
            "backend": backend_name,
            "l_mse": float(np.mean((l_hat - l0) ** 2)),
            "l_mae": float(np.mean(np.abs(l_hat - l0))),
            "r_mean_mse": float(np.mean((r_hat - r0) ** 2)),
            "r_mean_mae": float(np.mean(np.abs(r_hat - r0))),
            "r1_mse": r_mse_full[0],
            "r2_mse": r_mse_full[1],
            "r3_mse": r_mse_full[2],
            "r4_mse": r_mse_full[3],
            "r5_mse": r_mse_full[4],
            "r1_mae": r_mae_full[0],
            "r2_mae": r_mae_full[1],
            "r3_mae": r_mae_full[2],
            "r4_mae": r_mae_full[3],
            "r5_mae": r_mae_full[4],
        }
    )

    function_rows.append(
        {
            "scenario": scenario,
            "n": n_obs,
            "p": P,
            "alpha": ALPHA,
            "basis": basis_name,
            "basis_dim": basis_dim,
            "model": "xgb",
            "backend": backend_name,
            "beta_1": beta_full[0],
            "beta_2": beta_full[1],
            "beta_3": beta_full[2],
            "beta_4": beta_full[3],
            "beta_5": beta_full[4],
            "f_mse_obs": float(np.mean((f_hat_obs - f0_D) ** 2)),
            "f_ise_grid": float(np.mean((f_hat_grid - f_true_grid) ** 2)),
        }
    )

    prediction_frame = pd.DataFrame(
        {
            "scenario": scenario,
            "n": n_obs,
            "p": P,
            "alpha": ALPHA,
            "basis": basis_name,
            "basis_dim": basis_dim,
            "backend": backend_name,
            "obs_id": obs_id,
            "D": D,
            "Y": Y,
            "f0_D": f0_D,
            "l0": l0,
            "l_hat": l_hat,
            "y_resid": y_resid,
            "f_hat_obs": f_hat_obs,
            "z1": z_all[:, 0],
            "z2": z_all[:, 1] if basis_dim >= 2 else np.nan,
            "z3": z_all[:, 2] if basis_dim >= 3 else np.nan,
            "z4": z_all[:, 3] if basis_dim >= 4 else np.nan,
            "z5": z_all[:, 4] if basis_dim >= 5 else np.nan,
            "r0_1": r0_all[:, 0],
            "r0_2": r0_all[:, 1] if basis_dim >= 2 else np.nan,
            "r0_3": r0_all[:, 2] if basis_dim >= 3 else np.nan,
            "r0_4": r0_all[:, 3] if basis_dim >= 4 else np.nan,
            "r0_5": r0_all[:, 4] if basis_dim >= 5 else np.nan,
            "r_hat_1": r_hat[:, 0],
            "r_hat_2": r_hat[:, 1] if basis_dim >= 2 else np.nan,
            "r_hat_3": r_hat[:, 2] if basis_dim >= 3 else np.nan,
            "r_hat_4": r_hat[:, 3] if basis_dim >= 4 else np.nan,
            "r_hat_5": r_hat[:, 4] if basis_dim >= 5 else np.nan,
            "z_resid_1": z_resid[:, 0],
            "z_resid_2": z_resid[:, 1] if basis_dim >= 2 else np.nan,
            "z_resid_3": z_resid[:, 2] if basis_dim >= 3 else np.nan,
            "z_resid_4": z_resid[:, 3] if basis_dim >= 4 else np.nan,
            "z_resid_5": z_resid[:, 4] if basis_dim >= 5 else np.nan,
        }
    )
    prediction_rows.append(prediction_frame)

    for d_value, f_value, f_fit in zip(d_grid, f_true_grid, f_hat_grid):
        curve_rows.append(
            {
                "scenario": scenario,
                "n": n_obs,
                "p": P,
                "alpha": ALPHA,
                "basis": basis_name,
                "basis_dim": basis_dim,
                "model": "xgb",
                "backend": backend_name,
                "d_grid": float(d_value),
                "f_true": float(f_value),
                "f_curve": float(f_fit),
            }
        )

    oracle_beta, _, _, _ = np.linalg.lstsq(Z, f0_D, rcond=None)
    oracle_f_obs = Z @ oracle_beta
    oracle_f_grid = z_grid_all[:, :basis_dim] @ oracle_beta
    oracle_beta_full = np.full(5, np.nan)
    oracle_beta_full[:basis_dim] = oracle_beta

    function_rows.append(
        {
            "scenario": scenario,
            "n": n_obs,
            "p": P,
            "alpha": ALPHA,
            "basis": basis_name,
            "basis_dim": basis_dim,
            "model": "oracle",
            "backend": "oracle_basis_fit",
            "beta_1": oracle_beta_full[0],
            "beta_2": oracle_beta_full[1],
            "beta_3": oracle_beta_full[2],
            "beta_4": oracle_beta_full[3],
            "beta_5": oracle_beta_full[4],
            "f_mse_obs": float(np.mean((oracle_f_obs - f0_D) ** 2)),
            "f_ise_grid": float(np.mean((oracle_f_grid - f_true_grid) ** 2)),
        }
    )

    for d_value, f_value, f_fit in zip(d_grid, f_true_grid, oracle_f_grid):
        curve_rows.append(
            {
                "scenario": scenario,
                "n": n_obs,
                "p": P,
                "alpha": ALPHA,
                "basis": basis_name,
                "basis_dim": basis_dim,
                "model": "oracle",
                "backend": "oracle_basis_fit",
                "d_grid": float(d_value),
                "f_true": float(f_value),
                "f_curve": float(f_fit),
            }
        )

predictions_df = pd.concat(prediction_rows, ignore_index=True)
predictions_df["basis"] = pd.Categorical(predictions_df["basis"], ["deg1", "deg3", "deg5"], ordered=True)
predictions_df = predictions_df.sort_values(["basis", "obs_id"]).reset_index(drop=True)

nuisance_error_df = pd.DataFrame(nuisance_rows)
nuisance_error_df["basis"] = pd.Categorical(
    nuisance_error_df["basis"], ["deg1", "deg3", "deg5"], ordered=True
)
nuisance_error_df = nuisance_error_df.sort_values("basis").reset_index(drop=True)

function_summary_df = pd.DataFrame(function_rows)
function_summary_df["basis"] = pd.Categorical(
    function_summary_df["basis"], ["deg1", "deg3", "deg5"], ordered=True
)
function_summary_df["model"] = pd.Categorical(
    function_summary_df["model"], ["xgb", "oracle"], ordered=True
)
function_summary_df = function_summary_df.sort_values(["basis", "model"]).reset_index(drop=True)

curve_grid_df = pd.DataFrame(curve_rows)
curve_grid_df["basis"] = pd.Categorical(curve_grid_df["basis"], ["deg1", "deg3", "deg5"], ordered=True)
curve_grid_df["model"] = pd.Categorical(curve_grid_df["model"], ["xgb", "oracle"], ordered=True)
curve_grid_df = curve_grid_df.sort_values(["basis", "model", "d_grid"]).reset_index(drop=True)

predictions_path = RESULTS_DIR / "nlinear_predictions.csv"
nuisance_summary_path = RESULTS_DIR / "nlinear_nuisance_error_summary.csv"
function_summary_path = RESULTS_DIR / "nlinear_function_summary.csv"
curve_grid_path = RESULTS_DIR / "nlinear_curve_grid.csv"

predictions_df.to_csv(predictions_path, index=False)
nuisance_error_df.to_csv(nuisance_summary_path, index=False)
function_summary_df.to_csv(function_summary_path, index=False)
curve_grid_df.to_csv(curve_grid_path, index=False)

pd.set_option("display.max_rows", None)
pd.set_option("display.width", 180)

print(f"Saved {predictions_path}")
print(f"Saved {nuisance_summary_path}")
print(f"Saved {function_summary_path}")
print(f"Saved {curve_grid_path}")
print("\nFunction Summary")
print(
    function_summary_df.to_string(
        index=False,
        float_format=lambda value: f"{value:.6f}",
    )
)
print("\nNuisance Error Summary")
print(
    nuisance_error_df.to_string(
        index=False,
        float_format=lambda value: f"{value:.6f}",
    )
)
