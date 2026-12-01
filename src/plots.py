"""Plot helpers (matplotlib, headless). No dataset code, so train.py and metrics code can use them freely."""
import matplotlib

matplotlib.use("Agg")  # no display needed on Kaggle or servers
import matplotlib.pyplot as plt  # noqa: E402  (must come after use("Agg"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import confusion_matrix  # noqa: E402


def plot_confusion_matrix(y_true, y_pred, class_names, path, title=""):
    cm = confusion_matrix(y_true, y_pred, labels=range(len(class_names))).astype(float)
    cm = cm / np.maximum(cm.sum(1, keepdims=True), 1)       # row-normalise: each row = "what happens to class X"
    n = len(class_names)
    fig, ax = plt.subplots(figsize=(max(6, 0.45 * n), max(5, 0.4 * n)))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(class_names, rotation=90, fontsize=6)
    ax.set_yticklabels(class_names, fontsize=6)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title)
    fig.colorbar(im, fraction=0.03)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_reliability_diagram(bins: pd.DataFrame, ece: float, path, title=""):
    """Bars = accuracy per confidence bin; diagonal = perfect calibration. Bars below diagonal = over-confident."""
    ok = bins["count"] > 0
    mid = (bins["lo"] + bins["hi"]) / 2
    width = (bins["hi"] - bins["lo"]).iloc[0]
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.bar(mid[ok], bins["accuracy"][ok], width=width, edgecolor="k", alpha=0.7, label="accuracy")
    ax.plot([0, 1], [0, 1], "r--", label="perfect")
    ax.set_xlabel("confidence")
    ax.set_ylabel("accuracy")
    ax.set_title(f"{title}\nECE={ece:.3f}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def bar_with_errors(names, means, stds, path, title="", ylabel=""):
    """Bar chart of mean values with +/- std error bars (NaN std = no bar drawn)."""
    means = np.asarray(means, dtype=float)
    stds = np.nan_to_num(np.asarray(stds, dtype=float))
    fig, ax = plt.subplots(figsize=(max(5, 1.6 * len(names)), 4))
    x = np.arange(len(names))
    ax.bar(x, means, yerr=stds, capsize=4, color="tab:blue", alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_ylim(0, max(1.0, float(np.nanmax(means + stds)) * 1.1) if len(means) else 1.0)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
