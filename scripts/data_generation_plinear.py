from pathlib import Path

import numpy as np
import pandas as pd


# Global simulation settings.
BASE_SEED = 3407
RHO = 0.5
THETA0 = 1.0
P = 100
ACTIVE_SUPPORT = 20
SCENARIOS = [
    (1000, 0.1),
    (1000, 0.9),
    (2000, 0.1),
    (2000, 0.9),
]

# Save all generated datasets here and clear old pipeline artifacts first.
OUTPUT_DIR = Path(__file__).resolve().parents[1] / "data" / "plinear_data"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
for old_output in OUTPUT_DIR.glob("dml_sim_n*_p*_*.csv"):
    old_output.unlink()

# Keep the generated DataFrames in memory, keyed by scenario name.
SCENARIO_DATASETS = {}
LINEARITY_ROWS = []


for scenario_index, (n, alpha) in enumerate(SCENARIOS):
    # Use a deterministic seed per scenario.
    rng = np.random.default_rng(BASE_SEED + scenario_index)
    alpha_label = f"{alpha:.1f}".replace(".", "p")
    scenario_name = f"n{n}_p{P}_alpha{alpha_label}"

    # Generate X_i ~ N(0, Sigma) row-wise with Sigma_jk = rho^|j-k|.
    indices = np.arange(P)
    covariance = RHO ** np.abs(np.subtract.outer(indices, indices))
    X = rng.multivariate_normal(mean=np.zeros(P), cov=covariance, size=n)

    # Build the linear and nonlinear nuisance components on the first 20 covariates.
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
        + sum(((-1.0) ** j / j) * (np.cos(1.5 * X[:, j - 1]) - np.exp(-(1.5 ** 2) / 2.0)) for j in range(16, 21))
    )


    m0 = alpha * m_linear + (1.0 - alpha) * m_nonlinear
    g0 = alpha * g_linear + (1.0 - alpha) * g_nonlinear
    l0 = THETA0 * m0 + g0

    # Draw treatment and outcome using the partially linear model.
    nu = rng.normal(loc=0.0, scale=1.0, size=n)
    eps = rng.normal(loc=0.0, scale=1.0, size=n)
    D = m0 + nu
    Y = THETA0 * D + g0 + eps

    # Store the result as a DataFrame with X1, ..., Xp, D, Y.
    columns = [f"X{j}" for j in range(1, P + 1)] + ["D", "Y"]
    dataset = pd.DataFrame(np.column_stack((X, D, Y)), columns=columns)
    SCENARIO_DATASETS[scenario_name] = dataset

    # Measure how well the true nuisance functions can be approximated linearly by X.
    design = np.column_stack((np.ones(n), X))
    m_coef, _, _, _ = np.linalg.lstsq(design, m0, rcond=None)
    l_coef, _, _, _ = np.linalg.lstsq(design, l0, rcond=None)
    m_fitted = design @ m_coef
    l_fitted = design @ l_coef
    m_r2 = 1.0 - np.sum((m0 - m_fitted) ** 2) / np.sum((m0 - m0.mean()) ** 2)
    l_r2 = 1.0 - np.sum((l0 - l_fitted) ** 2) / np.sum((l0 - l0.mean()) ** 2)
    LINEARITY_ROWS.append(
        {
            "scenario": scenario_name,
            "n": n,
            "p": P,
            "alpha": alpha,
            "m0_linear_r2": float(m_r2),
            "l0_linear_r2": float(l_r2),
        }
    )

    # Save each scenario and print a short diagnostic summary.
    output_file = OUTPUT_DIR / f"dml_sim_n{n}_p{P}_alpha{alpha_label}.csv"
    dataset.to_csv(output_file, index=False)
    print(
        f"{scenario_name}: shape={dataset.shape}, "
        f"D(mean={dataset['D'].mean():.4f}, std={dataset['D'].std():.4f}), "
        f"Y(mean={dataset['Y'].mean():.4f}, std={dataset['Y'].std():.4f}), "
        f"linearity[R2 m0~X={m_r2:.4f}, l0~X={l_r2:.4f}]"
    )


LINEARITY_DF = pd.DataFrame(
    LINEARITY_ROWS,
    columns=["scenario", "n", "p", "alpha", "m0_linear_r2", "l0_linear_r2"],
).sort_values(["n", "alpha"]).reset_index(drop=True)

pd.set_option("display.width", 140)
print("\nLinearity Summary")
print(LINEARITY_DF.to_string(index=False, float_format=lambda value: f"{value:.6f}"))
