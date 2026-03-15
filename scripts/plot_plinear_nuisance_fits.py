from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")

from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from tqdm.auto import tqdm


# Plot saved DML nuisance outputs without refitting any estimators.
RESULTS_DIR = Path(__file__).resolve().parents[1] / "data" / "plinear_prediction"
FIGURE_DIR = Path(__file__).resolve().parents[1] / "figures" / "plinear"
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

for old_output in FIGURE_DIR.glob("plinear_nuisance_overlay_*.pdf"):
    old_output.unlink()
for old_output in FIGURE_DIR.glob("plinear_residual_scatter_*.pdf"):
    old_output.unlink()
for old_output in FIGURE_DIR.glob("plinear_truth_vs_estimate_*.pdf"):
    old_output.unlink()
for old_output in FIGURE_DIR.glob("plinear_ols_fwl_*.pdf"):
    old_output.unlink()
for old_output in FIGURE_DIR.glob("plinear_nuisance_fit_*.pdf"):
    old_output.unlink()

predictions_path = RESULTS_DIR / "plinear_predictions.csv"
theta_summary_path = RESULTS_DIR / "plinear_theta_summary.csv"

if not predictions_path.exists():
    raise FileNotFoundError(f"Missing saved predictions at {predictions_path}")
if not theta_summary_path.exists():
    raise FileNotFoundError(f"Missing theta summary at {theta_summary_path}")

predictions_df = pd.read_csv(predictions_path)
theta_summary_df = pd.read_csv(theta_summary_path)

DML_METHOD_ORDER = ["lasso", "rf", "mlp", "xgb"]
NUISANCE_METHOD_ORDER = DML_METHOD_ORDER + ["ols"]
METHOD_LABELS = {
    "lasso": "lasso",
    "rf": "rf",
    "mlp": "mlp",
    "xgb": "xgb",
    "ols": "ols baseline",
}
method_colors = {
    "lasso": "#1f77b4",
    "rf": "#d62728",
    "mlp": "#2ca02c",
    "xgb": "#ff7f0e",
    "ols": "#8c564b",
}
max_bins = 100

scenario_order = (
    predictions_df[["scenario", "n", "alpha"]]
    .drop_duplicates()
    .sort_values(["n", "alpha"])
    .reset_index(drop=True)
)


for _, scenario_row in tqdm(
    scenario_order.iterrows(),
    total=len(scenario_order),
    desc="Scenarios",
    unit="scenario",
):
    scenario = scenario_row["scenario"]
    scenario_predictions = predictions_df[predictions_df["scenario"] == scenario].copy()
    scenario_theta = theta_summary_df[theta_summary_df["scenario"] == scenario].copy()

    n = int(scenario_row["n"])
    alpha = float(scenario_row["alpha"])
    p = int(scenario_predictions["p"].iloc[0])
    alpha_label = f"{alpha:.1f}".replace(".", "p")
    linearity_label = "Mostly Nonlinear" if alpha < 0.5 else "Mostly Linear"
    sample_size_label = "Smaller Sample" if n < 2000 else "Larger Sample"
    title_text = (
        f"{linearity_label}, {sample_size_label} "
        rf"($\alpha = {alpha:.1f},\ n = {n},\ p = {p}$)"
    )

    # Use one de-duplicated copy of the truth indexed by obs_id for scenario-level sorting.
    truth_df = (
        scenario_predictions[["obs_id", "m0", "l0"]]
        .drop_duplicates(subset=["obs_id"])
        .sort_values("obs_id")
        .reset_index(drop=True)
    )
    m0 = truth_df["m0"].to_numpy()
    l0 = truth_df["l0"].to_numpy()

    method_frames = {}
    for method_name in NUISANCE_METHOD_ORDER:
        method_frame = (
            scenario_predictions[scenario_predictions["method"] == method_name]
            .sort_values("obs_id")
            .reset_index(drop=True)
        )
        if method_frame.empty:
            raise ValueError(f"Missing saved predictions for {scenario} / {method_name}")
        method_frames[method_name] = method_frame

    # Plot truth-sorted binned overlays for m_0(X) and ell_0(X).
    m_order = np.argsort(m0)
    l_order = np.argsort(l0)
    n_bins = min(max_bins, max(30, n // 20))
    m_bins = np.array_split(m_order, n_bins)
    l_bins = np.array_split(l_order, n_bins)
    m_index = np.arange(1, n_bins + 1)
    l_index = np.arange(1, n_bins + 1)

    m0_binned = np.array([m0[bin_index].mean() for bin_index in m_bins])
    l0_binned = np.array([l0[bin_index].mean() for bin_index in l_bins])

    overlay_fig, overlay_axes = plt.subplots(1, 2, figsize=(16.5, 5.5))

    overlay_axes[0].plot(m_index, m0_binned, color="black", linewidth=2.2, label="truth")
    for method_name in NUISANCE_METHOD_ORDER:
        m_hat = method_frames[method_name]["m_hat"].to_numpy()
        m_hat_binned = np.array([m_hat[bin_index].mean() for bin_index in m_bins])
        overlay_axes[0].plot(
            m_index,
            m_hat_binned,
            color=method_colors[method_name],
            linewidth=1.6,
            alpha=0.95,
            label=METHOD_LABELS[method_name],
        )
    overlay_axes[0].set_title(r"Treatment Nuisance: $m_0(X)$ and $\hat m(X)$")
    overlay_axes[0].set_xlabel(r"Bin of Observations Sorted by True $m_0(X)$")
    overlay_axes[0].set_ylabel("Value")

    overlay_axes[1].plot(l_index, l0_binned, color="black", linewidth=2.2, label="truth")
    for method_name in NUISANCE_METHOD_ORDER:
        l_hat = method_frames[method_name]["l_hat"].to_numpy()
        l_hat_binned = np.array([l_hat[bin_index].mean() for bin_index in l_bins])
        overlay_axes[1].plot(
            l_index,
            l_hat_binned,
            color=method_colors[method_name],
            linewidth=1.6,
            alpha=0.95,
            label=METHOD_LABELS[method_name],
        )
    overlay_axes[1].set_title(r"Outcome Nuisance: $\ell_0(X)$ and $\hat \ell(X)$")
    overlay_axes[1].set_xlabel(r"Bin of Observations Sorted by True $\ell_0(X)$")
    overlay_axes[1].set_ylabel("Value")

    handles, labels = overlay_axes[0].get_legend_handles_labels()
    overlay_fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=6,
        frameon=False,
        bbox_to_anchor=(0.5, -0.05),
    )
    overlay_fig.suptitle(title_text, fontsize=14, y=0.98)
    overlay_fig.subplots_adjust(top=0.82, bottom=0.24, wspace=0.24)

    overlay_output = FIGURE_DIR / f"plinear_nuisance_overlay_n{n}_p{p}_alpha{alpha_label}.pdf"
    overlay_fig.savefig(overlay_output, bbox_inches="tight")
    plt.close(overlay_fig)
    tqdm.write(f"Saved {overlay_output}")

    # Plot truth-vs-estimate calibration panels for m_0(X) and ell_0(X).
    calibration_fig, calibration_axes = plt.subplots(2, 5, figsize=(22, 8), sharex="row", sharey="row")
    m_all = [m0]
    l_all = [l0]
    for method_name in NUISANCE_METHOD_ORDER:
        m_all.append(method_frames[method_name]["m_hat"].to_numpy())
        l_all.append(method_frames[method_name]["l_hat"].to_numpy())

    m_min = min(values.min() for values in m_all)
    m_max = max(values.max() for values in m_all)
    l_min = min(values.min() for values in l_all)
    l_max = max(values.max() for values in l_all)
    m_pad = 0.05 * max(m_max - m_min, 1e-6)
    l_pad = 0.05 * max(l_max - l_min, 1e-6)
    m_line = np.linspace(m_min - m_pad, m_max + m_pad, 200)
    l_line = np.linspace(l_min - l_pad, l_max + l_pad, 200)

    for column_index, method_name in enumerate(NUISANCE_METHOD_ORDER):
        method_frame = method_frames[method_name]

        calibration_axes[0, column_index].scatter(
            m0,
            method_frame["m_hat"],
            s=7,
            alpha=0.28,
            color=method_colors[method_name],
            edgecolors="none",
        )
        calibration_axes[0, column_index].plot(m_line, m_line, color="black", linewidth=1.5)
        calibration_axes[0, column_index].set_title(METHOD_LABELS[method_name])
        calibration_axes[0, column_index].set_xlim(m_min - m_pad, m_max + m_pad)
        calibration_axes[0, column_index].set_ylim(m_min - m_pad, m_max + m_pad)
        calibration_axes[0, column_index].set_xlabel(r"true $m_0(X)$")

        calibration_axes[1, column_index].scatter(
            l0,
            method_frame["l_hat"],
            s=7,
            alpha=0.28,
            color=method_colors[method_name],
            edgecolors="none",
        )
        calibration_axes[1, column_index].plot(l_line, l_line, color="black", linewidth=1.5)
        calibration_axes[1, column_index].set_xlim(l_min - l_pad, l_max + l_pad)
        calibration_axes[1, column_index].set_ylim(l_min - l_pad, l_max + l_pad)
        calibration_axes[1, column_index].set_xlabel(r"true $\ell_0(X)$")

    calibration_axes[0, 0].set_ylabel(r"estimated $\hat m(X)$")
    calibration_axes[1, 0].set_ylabel(r"estimated $\hat \ell(X)$")
    calibration_fig.suptitle(title_text, fontsize=14, y=0.98)
    calibration_fig.subplots_adjust(top=0.88, bottom=0.10, wspace=0.18, hspace=0.25)

    calibration_output = FIGURE_DIR / f"plinear_truth_vs_estimate_n{n}_p{p}_alpha{alpha_label}.pdf"
    calibration_fig.savefig(calibration_output, bbox_inches="tight")
    plt.close(calibration_fig)
    tqdm.write(f"Saved {calibration_output}")

    # Plot orthogonalized residual scatters for all estimators, including OLS FWL.
    residual_method_order = NUISANCE_METHOD_ORDER
    residual_fig, residual_axes = plt.subplots(2, 3, figsize=(16, 10), sharex=True, sharey=True)
    residual_axes = residual_axes.ravel()
    legend_axis = residual_axes[-1]
    scenario_truth_d_resid = scenario_predictions["D"].to_numpy() - scenario_predictions["m0"].to_numpy()
    scenario_truth_y_resid = scenario_predictions["Y"].to_numpy() - scenario_predictions["l0"].to_numpy()
    x_limit = np.quantile(
        np.abs(np.concatenate([scenario_predictions["d_resid"].to_numpy(), scenario_truth_d_resid])),
        0.995,
    )
    y_limit = np.quantile(
        np.abs(np.concatenate([scenario_predictions["y_resid"].to_numpy(), scenario_truth_y_resid])),
        0.995,
    )
    x_limit = float(max(x_limit, 1e-6))
    y_limit = float(max(y_limit, 1e-6))
    x_line = np.linspace(-x_limit, x_limit, 200)

    for axis, method_name in zip(residual_axes[:-1], residual_method_order):
        method_frame = method_frames[method_name]
        theta_row = scenario_theta[scenario_theta["method"] == method_name].iloc[0]
        theta_hat = float(theta_row["theta_hat"])
        std_error = float(theta_row["std_error"])
        true_d_resid = method_frame["D"].to_numpy() - method_frame["m0"].to_numpy()
        true_y_resid = method_frame["Y"].to_numpy() - method_frame["l0"].to_numpy()

        axis.scatter(
            true_d_resid,
            true_y_resid,
            s=6,
            alpha=0.12,
            color="#555555",
            edgecolors="none",
            label="true residuals",
        )
        axis.scatter(
            method_frame["d_resid"],
            method_frame["y_resid"],
            s=6,
            alpha=0.48,
            color=method_colors[method_name],
            edgecolors="none",
            label="estimated residuals",
        )
        axis.plot(
            x_line,
            theta_hat * x_line,
            color="black",
            linewidth=1.8,
            label=rf"slope $\hat \theta$",
        )
        axis.axhline(0.0, color="#888888", linewidth=0.8, alpha=0.6)
        axis.axvline(0.0, color="#888888", linewidth=0.8, alpha=0.6)
        se_label = r"$\mathrm{HC1\ SE}(\hat \theta)$" if method_name == "ols" else r"$\mathrm{SE}(\hat \theta)$"
        axis.set_title(
            rf"{method_name}: $\hat \theta = {theta_hat:.3f}$"
            "\n"
            rf"{se_label} = {std_error:.3f}"
        )
        axis.set_xlim(-x_limit, x_limit)
        axis.set_ylim(-y_limit, y_limit)
        if method_name == "ols":
            axis.set_xlabel(r"$D - \hat m_{\mathrm{OLS}}(X)$")
            axis.set_ylabel(r"$Y - \hat \ell_{\mathrm{OLS}}(X)$")
        else:
            axis.set_xlabel(r"$D - \hat m(X)$")
            axis.set_ylabel(r"$Y - \hat \ell(X)$")

    legend_axis.axis("off")
    legend_handles = [
        Line2D([], [], linestyle="none", marker="o", color="#555555", markersize=6, alpha=0.12, label="true residuals"),
        Line2D([], [], linestyle="none", marker="o", color=method_colors["lasso"], markersize=6, alpha=0.48, label="estimated residuals"),
        Line2D([], [], color="black", linewidth=1.8, label=r"slope $\hat \theta$"),
    ]
    legend_axis.legend(handles=legend_handles, loc="center", frameon=False, fontsize=11)

    residual_fig.suptitle(title_text, fontsize=14, y=0.98)
    residual_fig.subplots_adjust(top=0.88, bottom=0.08, wspace=0.20, hspace=0.30)

    residual_output = FIGURE_DIR / f"plinear_residual_scatter_n{n}_p{p}_alpha{alpha_label}.pdf"
    residual_fig.savefig(residual_output, bbox_inches="tight")
    plt.close(residual_fig)
    tqdm.write(f"Saved {residual_output}")
