from pathlib import Path

import numpy as np
import pandas as pd


# Fixed nonlinear-treatment simulation settings.
BASE_SEED = 3407
RHO = 0.5
P = 100
N = 2000
ALPHA = 0.9
ACTIVE_SUPPORT = 20

OUTPUT_DIR = Path(__file__).resolve().parents[1] / "data" / "nlinear_data"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
for old_output in OUTPUT_DIR.glob("nlinear_sim_*.csv"):
    old_output.unlink()

scenario_name = f"n{N}_p{P}_alpha{str(ALPHA).replace('.', 'p')}"
rng = np.random.default_rng(BASE_SEED)

# Generate X_i ~ N(0, Sigma) with Toeplitz covariance Sigma_jk = rho^|j-k|.
indices = np.arange(P)
covariance = RHO ** np.abs(np.subtract.outer(indices, indices))
X = rng.multivariate_normal(mean=np.zeros(P), cov=covariance, size=N)

# Reuse the mostly-linear nuisance construction from the PLR study.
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

# Draw treatment and outcome with a nonlinear treatment effect.
nu = rng.normal(loc=0.0, scale=1.0, size=N)
eps = rng.normal(loc=0.0, scale=1.0, size=N)
D = m0 + nu
f0_D = np.sin(D) + 0.3 * D
Y = f0_D + g0 + eps

columns = [f"X{j}" for j in range(1, P + 1)] + ["D", "Y", "f0_D"]
dataset = pd.DataFrame(np.column_stack((X, D, Y, f0_D)), columns=columns)

output_path = OUTPUT_DIR / "nlinear_sim_n2000_p100_alpha0p9.csv"
dataset.to_csv(output_path, index=False)

print(
    f"{scenario_name}: shape={dataset.shape}, "
    f"D(mean={dataset['D'].mean():.4f}, std={dataset['D'].std():.4f}), "
    f"Y(mean={dataset['Y'].mean():.4f}, std={dataset['Y'].std():.4f}), "
    f"f0_D(mean={dataset['f0_D'].mean():.4f}, std={dataset['f0_D'].std():.4f})"
)
print(f"Saved {output_path}")
