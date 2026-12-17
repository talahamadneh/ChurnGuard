"""Paired development diagnostics only. Run python -m experiments.complexity."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline

from src.config import TABLES, PLOTS
from src.data_loader import load_train, folds
from src.model_factory import models
from src.preprocessing import preprocessing

GRIDS = {
    "KNN": ("n_neighbors", [1, 3, 5, 10, 20, 30, 50]),
    "Decision Tree": ("max_depth", [1, 2, 3, 5, 10, 15, 20, None]),
}


def measure():
    X, y, groups = load_train()
    if X.shape != (2279, 10):
        raise ValueError("Unexpected development data")
    for fold, (train, valid) in enumerate(folds(y, groups), 1):
        for name, (parameter, values) in GRIDS.items():
            for value in values:
                estimator = models()[name].set_params(**{parameter: value})
                pipe = make_pipeline(preprocessing(scale=name == "KNN"), estimator)
                pipe.fit(X.iloc[train], y.iloc[train])
                row = dict(model=name, parameter=parameter, value=str(value), fold=fold)
                for part, idx in [("train", train), ("validation", valid)]:
                    pred = pipe.predict_proba(X.iloc[idx])[:, 1] >= 0.5
                    row[part + "_accuracy"] = accuracy_score(y.iloc[idx], pred)
                    row[part + "_f1"] = f1_score(y.iloc[idx], pred, zero_division=0)
                row["gap"] = row["train_f1"] - row["validation_f1"]
                yield row


def plot(name, data):
    knn = name == "KNN"
    fig, ax = plt.subplots(figsize=(5, 2.9), layout="constrained")
    for part, color, marker in [("train", "#143755", "o"), ("validation", "#007C76", "s")]:
        ax.plot(data.value, data[part + "_f1_mean"], marker=marker,
                color=color, lw=2, label=part.title())
    ax.set(ylabel="Mean F1", xlabel="Neighbours (K)" if knn else "Maximum depth",
           ylim=(0.4, 1.04))
    ax.grid(axis="y", alpha=.25)
    ax.spines[["right", "top"]].set_visible(False)
    ax.legend(loc="lower left" if knn else "lower right", frameon=False, ncol=2)
    fig.savefig(PLOTS / ("complexity_knn.png" if knn else "complexity_tree.png"), dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    rows = pd.DataFrame(measure())
    summary = rows.drop(columns="fold").groupby(
        ["model", "parameter", "value"], sort=False
    ).agg(["mean", "std"])
    summary.columns = ["_".join(pair) for pair in summary.columns]
    summary = summary.reset_index()
    rows.to_csv(TABLES / "complexity_folds.csv", index=False)
    summary.to_csv(TABLES / "complexity_summary.csv", index=False)
    for model in GRIDS:
        plot(model, summary[summary.model == model])
    print(summary.round(4).to_string(index=False))
