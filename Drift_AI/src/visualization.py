"""High-quality visualization pack for DriftAI."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Iterable, Optional

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle

# Ensure repo root is importable when running this file directly
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

try:
    import seaborn as sns
except ImportError:  # pragma: no cover - seaborn optional
    sns = None

from src import config


def _apply_style(theme: str = "light"):
    palette = config.LIGHT_PALETTE if theme == "light" else config.DARK_PALETTE
    plt.rcParams.update(
        {
            "axes.facecolor": "#f7f7fb" if theme == "light" else "#0b1021",
            "figure.facecolor": "#ffffff" if theme == "light" else "#0b1021",
            "axes.edgecolor": "#c7c7d1" if theme == "light" else "#2a325a",
            "axes.labelcolor": "#111219" if theme == "light" else "#f2f4ff",
            "xtick.color": "#111219" if theme == "light" else "#e7e9ff",
            "ytick.color": "#111219" if theme == "light" else "#e7e9ff",
            "grid.color": "#dfe2eb" if theme == "light" else "#1d2542",
            "font.family": config.FONT_FAMILY,
            "axes.titleweight": "bold",
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "axes.grid": True,
        }
    )
    return palette


def _save(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=config.FIG_DPI, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def actual_vs_pred_plot(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    path: Path,
    title: str = "Actual vs Predicted Drift Angle",
    theme: str = "light",
):
    """Scatter with identity line, marginals, and correlation."""
    palette = _apply_style(theme)
    corr = np.corrcoef(y_true, y_pred)[0, 1]

    if sns:
        g = sns.JointGrid(x=y_true, y=y_pred, height=7.5, ratio=55, space=0.08)
        g.plot_joint(
            plt.scatter,
            alpha=0.35,
            color=palette[0],
            edgecolor="none",
        )
        lims = [
            min(y_true.min(), y_pred.min()),
            max(y_true.max(), y_pred.max()),
        ]
        g.ax_joint.plot(lims, lims, ls="--", color=palette[1], lw=2, label="Identity")
        g.ax_joint.set_xlabel("Actual (deg)")
        g.ax_joint.set_ylabel("Predicted (deg)")
        g.ax_joint.legend()
        sns.histplot(y_true, ax=g.ax_marg_x, color=palette[2], kde=True, alpha=0.6)
        sns.histplot(y_pred, ax=g.ax_marg_y, color=palette[3], kde=True, alpha=0.6, orientation="horizontal")
        g.fig.suptitle(f"{title}\nCorrelation = {corr:.3f}", y=1.02)
        _save(g.fig, path)
    else:
        fig, ax = plt.subplots(figsize=config.FIG_FIGSIZE)
        ax.scatter(y_true, y_pred, alpha=0.35, color=palette[0])
        lims = [
            min(y_true.min(), y_pred.min()),
            max(y_true.max(), y_pred.max()),
        ]
        ax.plot(lims, lims, ls="--", color=palette[1], lw=2, label="Identity")
        ax.set_title(f"{title} (r={corr:.3f})")
        ax.set_xlabel("Actual (deg)")
        ax.set_ylabel("Predicted (deg)")
        ax.legend()
        _save(fig, path)


def residual_error_plot(
    residuals: np.ndarray,
    path: Path,
    title: str = "Residual Error Distribution",
    theme: str = "light",
):
    """Histogram + KDE of residuals with summary stats."""
    palette = _apply_style(theme)
    mu = float(np.mean(residuals))
    sigma = float(np.std(residuals))
    var = float(np.var(residuals))

    fig, ax = plt.subplots(figsize=config.FIG_FIGSIZE)
    bins = max(25, int(len(residuals) ** 0.5))
    ax.hist(residuals, bins=bins, color=palette[0], alpha=0.55, density=True, label="Residuals")
    if sns:
        sns.kdeplot(residuals, ax=ax, color=palette[1], lw=2, fill=True, alpha=0.25, label="KDE")

    ax.axvline(0, color=palette[3], linestyle="--", lw=2, label="No Error")
    ax.set_title(title)
    ax.set_xlabel("Predicted - Actual (deg)")
    ax.set_ylabel("Density")
    ax.text(
        0.02,
        0.95,
        f"Mean: {mu:.3f}\nStd: {sigma:.3f}\nVar: {var:.3f}",
        transform=ax.transAxes,
        fontsize=10,
        verticalalignment="top",
        bbox=dict(boxstyle="round", facecolor="#ffffffaa", edgecolor="none"),
    )
    ax.legend()
    _save(fig, path)


def feature_importance_plot(
    features: Iterable[str],
    importances: Iterable[float],
    path: Path,
    title: str = "Random Forest Feature Importance",
    theme: str = "light",
):
    """Horizontal bar chart with value labels."""
    palette = _apply_style(theme)
    features, importances = zip(*sorted(zip(features, importances), key=lambda x: x[1], reverse=True))

    fig, ax = plt.subplots(figsize=(9, 7))
    bars = ax.barh(features, importances, color=palette[0], alpha=0.9)
    ax.invert_yaxis()
    ax.set_xlabel("Importance")
    ax.set_title(title)
    for bar in bars:
        width = bar.get_width()
        ax.text(width + 0.002, bar.get_y() + bar.get_height() / 2, f"{width:.3f}", va="center", ha="left")
    _save(fig, path)


def drift_angle_vector_plot(
    angle_deg: float,
    path: Path,
    title: str = "Drift Angle Vector",
    theme: str = "light",
):
    """Arrow plot on a circular grid."""
    palette = _apply_style(theme)
    theta = math.radians(angle_deg)
    x, y = math.cos(theta), math.sin(theta)

    fig, ax = plt.subplots(figsize=config.FIG_FIGSIZE, subplot_kw={"aspect": "equal"})
    circle = Circle((0, 0), 1.0, facecolor="none", edgecolor=palette[2], linestyle="--", alpha=0.7)
    ax.add_patch(circle)
    ax.quiver(0, 0, x, y, angles="xy", scale_units="xy", scale=1, color=palette[0], width=0.015, alpha=0.9)
    ax.quiver(0, 0, 0.8 * x, 0.8 * y, angles="xy", scale_units="xy", scale=1, color=palette[0], alpha=0.2)
    ax.set_xlim(-1.1, 1.1)
    ax.set_ylim(-1.1, 1.1)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(f"{title}: {angle_deg:.1f}°")
    _save(fig, path)


def model_comparison_chart(
    metrics: dict,
    path: Path,
    title: str = "Model Comparison",
    theme: str = "light",
):
    """Side-by-side bar chart for R2 and MSE."""
    palette = _apply_style(theme)
    models = list(metrics.keys())
    r2_vals = [metrics[m]["R2"] for m in models]
    mse_vals = [metrics[m]["MSE"] for m in models]

    x = np.arange(len(models))
    width = 0.35
    fig, ax = plt.subplots(figsize=config.FIG_FIGSIZE)
    bars1 = ax.bar(x - width / 2, r2_vals, width, label="R²", color=palette[0])
    bars2 = ax.bar(x + width / 2, mse_vals, width, label="MSE", color=palette[1])
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_title(title)
    ax.legend()
    for bars in (bars1, bars2):
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, height, f"{height:.3f}", ha="center", va="bottom")
    _save(fig, path)


def training_curve_plot(
    history: dict,
    path: Path,
    title: str = "Training Curve",
    theme: str = "light",
):
    """Train vs validation loss with early-stopping indicator."""
    palette = _apply_style(theme)
    train = history.get("loss", [])
    val = history.get("val_loss", [])
    best_epoch = int(np.argmin(val)) if val else 0

    fig, ax = plt.subplots(figsize=config.FIG_FIGSIZE)
    ax.plot(train, label="Train Loss", color=palette[0], lw=2)
    ax.plot(val, label="Val Loss", color=palette[1], lw=2)
    ax.axvline(best_epoch, color=palette[2], linestyle="--", alpha=0.7, label=f"Early Stop @ {best_epoch}")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE Loss")
    ax.set_title(title)
    ax.legend()
    _save(fig, path)


def interactive_surface_plotly(
    X: np.ndarray,
    y: np.ndarray,
    path: Path,
    feature_x: int = 0,
    feature_y: int = 1,
    title: str = "Steering vs Speed vs Drift Angle",
):
    """Create a Plotly 3D surface and save HTML."""
    import plotly.graph_objects as go

    xi = X[:, feature_x]
    yi = X[:, feature_y]
    fig = go.Figure(
        data=[
            go.Mesh3d(
                x=xi,
                y=yi,
                z=y,
                colorbar_title="Drift Angle",
                colorscale="Viridis",
                opacity=0.85,
            )
        ]
    )
    fig.update_layout(
        title=title,
        scene=dict(
            xaxis_title="Speed (km/h)",
            yaxis_title="Steering (deg)",
            zaxis_title="Drift Angle (deg)",
        ),
    )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(path))


def dashboard_mockup(path: Path, theme: str = "light"):
    """Produce a static dashboard mockup using matplotlib shapes."""
    palette = _apply_style(theme)
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis("off")

    # Header
    ax.add_patch(plt.Rectangle((0, 5.2), 10, 0.8, color=palette[0], alpha=0.9))
    ax.text(0.3, 5.55, "DriftAI Dashboard", color="white", fontsize=14, weight="bold")

    # Panels
    def panel(x, y, w, h, label):
        ax.add_patch(plt.Rectangle((x, y), w, h, color="#ffffff11", ec=palette[2], lw=1.5))
        ax.text(x + 0.2, y + h - 0.3, label, color=palette[3], fontsize=10, weight="bold")

    panel(0.4, 3.6, 4.6, 1.4, "Model Comparison")
    panel(5.4, 3.6, 4.2, 1.4, "Feature Importance")
    panel(0.4, 1.6, 9.2, 1.7, "Real-time Drift Vector")
    panel(0.4, 0.3, 9.2, 1.0, "Controls & Telemetry")

    # Decorative spark lines
    x = np.linspace(0.5, 4.5, 40)
    ax.plot(x, 1.1 * np.sin(x * 1.5) + 4.0, color=palette[1], lw=2, alpha=0.8)
    ax.plot(x + 5, 0.9 * np.cos(x * 1.3) + 2.5, color=palette[0], lw=2, alpha=0.8)

    ax.text(7.0, 0.5, "Neon Dark UI • Interactive • Download CSV", color=palette[1], fontsize=10)
    _save(fig, path)


