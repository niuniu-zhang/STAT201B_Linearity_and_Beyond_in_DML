from pathlib import Path
import copy
import re
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings(
    "ignore",
    message=".*Falling back to prediction using DMatrix due to mismatched devices.*",
    category=UserWarning,
)

from doubleml import DoubleMLData, DoubleMLPLR
from sklearn.ensemble import RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LassoCV, LinearRegression
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from tqdm.auto import tqdm
from xgboost import XGBRegressor

warnings.filterwarnings("ignore", category=ConvergenceWarning)


# Fixed run settings for reproducible estimation.
BASE_SEED = 3407
THETA0 = 1.0
ACTIVE_SUPPORT = 20
N_FOLDS = 2
DML_FIT_N_JOBS = 1
DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "plinear_data"
RESULTS_DIR = Path(__file__).resolve().parents[1] / "data" / "plinear_prediction"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

for old_output in RESULTS_DIR.glob("plinear_*.csv"):
    old_output.unlink()

DATASET_PATHS = sorted(DATA_DIR.glob("dml_sim_n*_p100_alpha*.csv"))
if not DATASET_PATHS:
    raise FileNotFoundError(f"No generated datasets found in {DATA_DIR}")

PREDICTION_ROWS = []
THETA_ROWS = []
NUISANCE_ERROR_ROWS = []


for scenario_index, dataset_path in enumerate(
    tqdm(DATASET_PATHS, desc="Datasets", unit="dataset")
):
    match = re.fullmatch(
        r"dml_sim_n(?P<n>\d+)_p(?P<p>\d+)_alpha(?P<alpha_label>\d+p\d+)\.csv",
        dataset_path.name,
    )
    if match is None:
        raise ValueError(f"Unexpected dataset filename: {dataset_path.name}")

    n = int(match.group("n"))
    p = int(match.group("p"))
    alpha_label = match.group("alpha_label")
    alpha = float(alpha_label.replace("p", "."))
    scenario = f"n{n}_p{p}_alpha{alpha_label}"
    scenario_seed = BASE_SEED + scenario_index

    # Load the simulated dataset and recover the true nuisance functions on the realized X rows.
    df = pd.read_csv(dataset_path)
    x_cols = [column for column in df.columns if column.startswith("X")]
    X = df[x_cols].to_numpy()
    obs_id = np.arange(n)
    dml_data = DoubleMLData(df, y_col="Y", d_cols="D", x_cols=x_cols)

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
    m0 = alpha * m_linear + (1.0 - alpha) * m_nonlinear
    g0 = alpha * g_linear + (1.0 - alpha) * g_nonlinear
    l0 = THETA0 * m0 + g0

    # Build deterministic nuisance learners for DML.
    lasso_backend = Pipeline(
        [
            ("scale", StandardScaler()),
            (
                "model",
                LassoCV(
                    cv=3,
                    max_iter=5000,
                    random_state=scenario_seed,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    rf_backend = RandomForestRegressor(
        n_estimators=200,
        min_samples_leaf=5,
        random_state=scenario_seed,
        n_jobs=-1,
    )

    mlp_backend = Pipeline(
        [
            ("scale", StandardScaler()),
            (
                "model",
                MLPRegressor(
                    random_state=scenario_seed,
                    hidden_layer_sizes=(64, 64),
                    activation="tanh",
                    max_iter=1000,
                    early_stopping=True,
                    n_iter_no_change=20,
                    validation_fraction=0.1,
                    learning_rate_init=0.001,
                    alpha=0.0001,
                ),
            ),
        ]
    )

    xgb_backend = XGBRegressor(
        objective="reg:squarederror",
        n_estimators=300,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        tree_method="hist",
        device="cuda",
        random_state=scenario_seed,
        n_jobs=-1,
    )

    method_specs = [
        ("lasso", lasso_backend, "sklearn_lasso_cpu"),
        ("rf", rf_backend, "sklearn_rf_cpu"),
        ("mlp", mlp_backend, "sklearn_mlp_cpu"),
        ("xgb", xgb_backend, "xgboost_gpu"),
    ]

    # Fit each DML estimator once and save the cross-fitted nuisance outputs.
    for method_name, estimator_template, backend_name in tqdm(
        method_specs,
        desc=f"{scenario}",
        leave=False,
        unit="method",
    ):
        np.random.seed(scenario_seed)
        dml_plr = DoubleMLPLR(
            dml_data,
            ml_l=copy.deepcopy(estimator_template),
            ml_m=copy.deepcopy(estimator_template),
            n_folds=N_FOLDS,
            n_rep=1,
            score="partialling out",
        )
        dml_plr.fit(n_jobs_cv=DML_FIT_N_JOBS, store_predictions=True)

        theta_hat = float(dml_plr.coef[0])
        std_error = float(dml_plr.se[0])
        m_hat = dml_plr.predictions["ml_m"][:, 0, 0]
        l_hat = dml_plr.predictions["ml_l"][:, 0, 0]
        d_resid = df["D"].to_numpy() - m_hat
        y_resid = df["Y"].to_numpy() - l_hat

        THETA_ROWS.append(
            {
                "scenario": scenario,
                "n": n,
                "p": p,
                "alpha": alpha,
                "method": method_name,
                "backend": backend_name,
                "theta_hat": theta_hat,
                "std_error": std_error,
            }
        )

        NUISANCE_ERROR_ROWS.append(
            {
                "scenario": scenario,
                "n": n,
                "p": p,
                "alpha": alpha,
                "method": method_name,
                "backend": backend_name,
                "m_mse": float(np.mean((m_hat - m0) ** 2)),
                "m_mae": float(np.mean(np.abs(m_hat - m0))),
                "l_mse": float(np.mean((l_hat - l0) ** 2)),
                "l_mae": float(np.mean(np.abs(l_hat - l0))),
            }
        )

        prediction_frame = pd.DataFrame(
            {
                "scenario": scenario,
                "n": n,
                "p": p,
                "alpha": alpha,
                "method": method_name,
                "backend": backend_name,
                "obs_id": obs_id,
                "Y": df["Y"].to_numpy(),
                "D": df["D"].to_numpy(),
                "m0": m0,
                "l0": l0,
                "m_hat": m_hat,
                "l_hat": l_hat,
                "d_resid": d_resid,
                "y_resid": y_resid,
                "theta_hat": theta_hat,
                "std_error": std_error,
            }
        )
        PREDICTION_ROWS.append(prediction_frame)

    # Fit the OLS baseline Y ~ D + X and keep only the coefficient summary.
    X_ols = df[["D"] + x_cols].to_numpy()
    y_ols = df["Y"].to_numpy()
    ols = LinearRegression(n_jobs=-1)
    ols.fit(X_ols, y_ols)
    theta_hat_ols = float(ols.coef_[0])

    # Compute the HC1 robust standard error for the coefficient on D in Y ~ D + X.
    design_ols = np.column_stack((np.ones(n), X_ols))
    ols_coef = np.concatenate(([float(ols.intercept_)], ols.coef_))
    ols_resid = y_ols - design_ols @ ols_coef
    xtx_inv = np.linalg.inv(design_ols.T @ design_ols)
    meat = design_ols.T @ ((ols_resid[:, None] ** 2) * design_ols)
    hc1_scale = n / max(n - design_ols.shape[1], 1)
    robust_cov = hc1_scale * xtx_inv @ meat @ xtx_inv
    ols_std_error = float(np.sqrt(max(robust_cov[1, 1], 0.0)))

    ols_m = LinearRegression(n_jobs=-1)
    ols_l = LinearRegression(n_jobs=-1)
    ols_m.fit(X, df["D"].to_numpy())
    ols_l.fit(X, df["Y"].to_numpy())
    m_hat_ols = ols_m.predict(X)
    l_hat_ols = ols_l.predict(X)
    d_resid_ols = df["D"].to_numpy() - m_hat_ols
    y_resid_ols = df["Y"].to_numpy() - l_hat_ols
    THETA_ROWS.append(
        {
            "scenario": scenario,
            "n": n,
            "p": p,
            "alpha": alpha,
            "method": "ols",
            "backend": "sklearn_ols_cpu",
            "theta_hat": theta_hat_ols,
            "std_error": ols_std_error,
        }
    )
    PREDICTION_ROWS.append(
        pd.DataFrame(
            {
                "scenario": scenario,
                "n": n,
                "p": p,
                "alpha": alpha,
                "method": "ols",
                "backend": "sklearn_ols_cpu",
                "obs_id": obs_id,
                "Y": df["Y"].to_numpy(),
                "D": df["D"].to_numpy(),
                "m0": m0,
                "l0": l0,
                "m_hat": m_hat_ols,
                "l_hat": l_hat_ols,
                "d_resid": d_resid_ols,
                "y_resid": y_resid_ols,
                "theta_hat": theta_hat_ols,
                "std_error": ols_std_error,
            }
        )
    )


PREDICTIONS_DF = pd.concat(PREDICTION_ROWS, ignore_index=True)
PREDICTIONS_DF = PREDICTIONS_DF.sort_values(["n", "alpha", "method", "obs_id"]).reset_index(
    drop=True
)

THETA_SUMMARY_DF = pd.DataFrame(
    THETA_ROWS,
    columns=[
        "scenario",
        "n",
        "p",
        "alpha",
        "method",
        "backend",
        "theta_hat",
        "std_error",
    ],
)
THETA_SUMMARY_DF["method"] = pd.Categorical(
    THETA_SUMMARY_DF["method"],
    categories=["lasso", "rf", "mlp", "xgb", "ols"],
    ordered=True,
)
THETA_SUMMARY_DF = THETA_SUMMARY_DF.sort_values(["n", "alpha", "method"]).reset_index(
    drop=True
)

NUISANCE_ERROR_DF = pd.DataFrame(
    NUISANCE_ERROR_ROWS,
    columns=[
        "scenario",
        "n",
        "p",
        "alpha",
        "method",
        "backend",
        "m_mse",
        "m_mae",
        "l_mse",
        "l_mae",
    ],
)
NUISANCE_ERROR_DF["method"] = pd.Categorical(
    NUISANCE_ERROR_DF["method"],
    categories=["lasso", "rf", "mlp", "xgb"],
    ordered=True,
)
NUISANCE_ERROR_DF = NUISANCE_ERROR_DF.sort_values(["n", "alpha", "method"]).reset_index(
    drop=True
)

predictions_path = RESULTS_DIR / "plinear_predictions.csv"
theta_summary_path = RESULTS_DIR / "plinear_theta_summary.csv"
nuisance_error_path = RESULTS_DIR / "plinear_nuisance_error_summary.csv"

PREDICTIONS_DF.to_csv(predictions_path, index=False)
THETA_SUMMARY_DF.to_csv(theta_summary_path, index=False)
NUISANCE_ERROR_DF.to_csv(nuisance_error_path, index=False)

pd.set_option("display.max_rows", None)
pd.set_option("display.width", 180)

print(f"Saved {predictions_path}")
print(f"Saved {theta_summary_path}")
print(f"Saved {nuisance_error_path}")
print("\nTheta Summary")
print(
    THETA_SUMMARY_DF.to_string(
        index=False,
        na_rep="NaN",
        float_format=lambda value: f"{value:.6f}",
    )
)
print("\nNuisance Error Summary")
print(
    NUISANCE_ERROR_DF.to_string(
        index=False,
        float_format=lambda value: f"{value:.6f}",
    )
)
