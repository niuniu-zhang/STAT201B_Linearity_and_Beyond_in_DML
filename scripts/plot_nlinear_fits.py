import os
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")

from matplotlib import pyplot as plt


RESULTS_DIR = Path(__file__).resolve().parents[1] / "data" / "nlinear_prediction"
FIGURE_DIR = Path(__file__).resolve().parents[1] / "figures" / "nlinear"
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

for old_output in FIGURE_DIR.glob("nlinear_*.pdf"):
    old_output.unlink()

predictions_path = RESULTS_DIR / "nlinear_predictions.csv"
function_summary_path = RESULTS_DIR / "nlinear_function_summary.csv"
curve_grid_path = RESULTS_DIR / "nlinear_curve_grid.csv"

if not predictions_path.exists():
    raise FileNotFoundError(f"Missing saved predictions at {predictions_path}")
if not function_summary_path.exists():
    raise FileNotFoundError(f"Missing function summary at {function_summary_path}")
if not curve_grid_path.exists():
    raise FileNotFoundError(f"Missing curve grid at {curve_grid_path}")

predictions_df = pd.read_csv(predictions_path)
function_summary_df = pd.read_csv(function_summary_path)
curve_grid_df = pd.read_csv(curve_grid_path)

basis_order = ["deg1", "deg3", "deg5"]
basis_labels = {
    "deg1": r"$Z = (D)$",
    "deg3": r"$Z = (D, D^2, D^3)$",
    "deg5": r"$Z = (D, D^2, D^3, D^4, D^5)$",
}
basis_colors = {
    "deg1": "#1f77b4",
    "deg3": "#d62728",
    "deg5": "#2ca02c",
}
title_text = r"Nonlinear-Effect Scenario (mostly linear nuisance setting, $n = 2000,\ p = 100$)"

# Plot the true treatment-response curve together with estimated and oracle basis fits.
curve_fig, curve_ax = plt.subplots(figsize=(11.5, 6.5))
true_curve = (
    curve_grid_df[curve_grid_df["model"] == "xgb"][["d_grid", "f_true"]]
    .drop_duplicates()
    .sort_values("d_grid")
)
curve_ax.plot(
    true_curve["d_grid"],
    true_curve["f_true"],
    color="black",
    linewidth=2.4,
    label=r"true $f_0(D)$",
)

for basis_name in basis_order:
    xgb_curve = curve_grid_df[
        (curve_grid_df["basis"] == basis_name) & (curve_grid_df["model"] == "xgb")
    ].sort_values("d_grid")
    oracle_curve = curve_grid_df[
        (curve_grid_df["basis"] == basis_name) & (curve_grid_df["model"] == "oracle")
    ].sort_values("d_grid")

    curve_ax.plot(
        xgb_curve["d_grid"],
        xgb_curve["f_curve"],
        color=basis_colors[basis_name],
        linewidth=1.9,
        alpha=0.95,
        label=rf"{basis_labels[basis_name]}: $\hat f$",
    )
    curve_ax.plot(
        oracle_curve["d_grid"],
        oracle_curve["f_curve"],
        color=basis_colors[basis_name],
        linewidth=1.7,
        linestyle="--",
        alpha=0.50,
        label=rf"{basis_labels[basis_name]}: oracle",
    )

curve_ax.set_title(title_text)
curve_ax.set_xlabel(r"$D$")
curve_ax.set_ylabel(r"Treatment response")
curve_ax.legend(frameon=False, ncol=2)
curve_fig.tight_layout()

function_curve_output = FIGURE_DIR / "nlinear_function_curves.pdf"
curve_fig.savefig(function_curve_output, bbox_inches="tight")
plt.close(curve_fig)
print(f"Saved {function_curve_output}")

# Plot truth-versus-fit scatter panels for each basis.
truth_vs_fit_fig, truth_vs_fit_axes = plt.subplots(1, 3, figsize=(17, 5.5), sharex=True, sharey=True)

all_values = [predictions_df["f0_D"].to_numpy(), predictions_df["f_hat_obs"].to_numpy()]
for basis_name in basis_order:
    beta_row = function_summary_df[
        (function_summary_df["basis"] == basis_name) & (function_summary_df["model"] == "oracle")
    ].iloc[0]
    beta_values = beta_row[["beta_1", "beta_2", "beta_3", "beta_4", "beta_5"]].to_numpy(dtype=float)
    basis_dim = int(beta_row["basis_dim"])
    D_basis = np.column_stack([predictions_df["D"].to_numpy() ** j for j in range(1, 6)])
    oracle_obs = D_basis[:, :basis_dim] @ beta_values[:basis_dim]
    all_values.append(oracle_obs)

value_min = min(values.min() for values in all_values)
value_max = max(values.max() for values in all_values)
value_pad = 0.05 * max(value_max - value_min, 1e-6)
diagonal = np.linspace(value_min - value_pad, value_max + value_pad, 200)

for axis, basis_name in zip(truth_vs_fit_axes, basis_order):
    basis_frame = predictions_df[predictions_df["basis"] == basis_name].sort_values("obs_id")
    oracle_row = function_summary_df[
        (function_summary_df["basis"] == basis_name) & (function_summary_df["model"] == "oracle")
    ].iloc[0]
    beta_values = oracle_row[["beta_1", "beta_2", "beta_3", "beta_4", "beta_5"]].to_numpy(dtype=float)
    basis_dim = int(oracle_row["basis_dim"])
    D_basis = np.column_stack([basis_frame["D"].to_numpy() ** j for j in range(1, 6)])
    oracle_obs = D_basis[:, :basis_dim] @ beta_values[:basis_dim]

    axis.scatter(
        basis_frame["f0_D"],
        oracle_obs,
        s=9,
        alpha=0.18,
        color="#666666",
        edgecolors="none",
        label="oracle",
    )
    axis.scatter(
        basis_frame["f0_D"],
        basis_frame["f_hat_obs"],
        s=9,
        alpha=0.35,
        color=basis_colors[basis_name],
        edgecolors="none",
        label="xgb",
    )
    axis.plot(diagonal, diagonal, color="black", linewidth=1.5)
    axis.set_title(basis_labels[basis_name])
    axis.set_xlabel(r"true $f_0(D_i)$")
    axis.set_xlim(value_min - value_pad, value_max + value_pad)
    axis.set_ylim(value_min - value_pad, value_max + value_pad)

truth_vs_fit_axes[0].set_ylabel(r"fitted value")
truth_vs_fit_axes[-1].legend(frameon=False, loc="lower right")
truth_vs_fit_fig.suptitle(title_text, fontsize=14, y=0.98)
truth_vs_fit_fig.subplots_adjust(top=0.84, bottom=0.14, wspace=0.18)

truth_vs_fit_output = FIGURE_DIR / "nlinear_truth_vs_fit.pdf"
truth_vs_fit_fig.savefig(truth_vs_fit_output, bbox_inches="tight")
plt.close(truth_vs_fit_fig)
print(f"Saved {truth_vs_fit_output}")
