"""Average the model comparison over several seeds.

Each seed redraws both the attack episodes and the model initialization, so th esopread across seeds covers both sources of randomness
"""
import numpy as np
import pandas as pd

from .config import OUT_DIR
from .nodes import aggregate_windows
from .attack import plan_episodes, build_labeled_nodes
from .features import add_ratio_features
from .models import compare_models, evaluate


def sweep(sessions, seeds=(42, 43, 44, 45, 46)):
    """Regenerate attacks and retrain at each seed. Returns one row per slice."""

    rows = []
    for seed in seeds:
        episodes = plan_episodes(aggregate_windows(sessions), seed=seed)
        nodes = add_ratio_features(build_labeled_nodes(sessions, episodes))

        for label, y, k, a, s in compare_models(nodes, seed=seed):
            m = evaluate(y, s, label)
            rows.append({"seed": seed, "model": label, "slice": "all",
                     "n": int(y.sum()), "precision": m["precision"],
                     "recall": m["recall"], "f1": m["f1"],
                     "pr_auc": m["pr_auc"]})

            for val in sorted(set(k) - {0}):
                mask = (y == 1) & (k == val)
                rows.append({"seed": seed, "model": label, "slice": f"k={int(val)}",
                            "n": int(mask.sum()), "recall": (s[mask] >= 0.5).mean()})

            for val in sorted(set(a) - {0.0}):
                mask = (y == 1) & np.isclose(a, val)
                rows.append({"seed": seed, "model": label, "slice": f"alpha={float(val):.2f}",
                             "n": int(mask.sum()), "recall": (s[mask] >= 0.5).mean()})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    from .data import load_raw, build_sessions, filter_sessions

    sessions, _ = filter_sessions(build_sessions(load_raw()))
    df = sweep(sessions)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_DIR / "sweep.csv", index=False)

    summary = (df.groupby(["slice", "model"])
               .agg(n=("n", "mean"),
                    recall=("recall", "mean"),
                    recall_sd=("recall", "std"),
                    precisions=("precision", "mean"),
                    f1=("f1", "mean"),
                    pr_auc=("pr_auc", "mean"),
                    pr_auc_sd=("pr_auc", "std")))

    print(summary.round(3).to_string())
    print(f"\nsaved {OUT_DIR / 'sweep.csv'}")
