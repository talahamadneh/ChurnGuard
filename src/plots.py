import matplotlib.pyplot as plt
import numpy as np

from .config import PLOTS
from .evaluation import METRICS


def compare(summary, stem):
    labels = summary.model
    if summary.variant.nunique() > 1:
        labels = labels + " / " + summary.variant
    fig, axes = plt.subplots(1, 5, figsize=(14, 4), sharey=True)
    y = np.arange(len(labels))
    for ax, metric in zip(axes, METRICS):
        ax.errorbar(summary[metric+"_mean"], y, xerr=summary[metric+"_std"],
                    fmt="o", color="#147876", capsize=3)
        ax.set(yticks=y, yticklabels=labels, title=metric.upper(),
               xlim=(-.07, 1.07), xticks=[0, .5, 1])
        ax.grid(alpha=.3)
    axes[0].invert_yaxis()
    fig.suptitle("Training CV | mean and one sample standard deviation")
    fig.tight_layout()
    PLOTS.mkdir(parents=True, exist_ok=True)
    fig.savefig(PLOTS / (stem+".png"), dpi=300, bbox_inches="tight")
    plt.show()
