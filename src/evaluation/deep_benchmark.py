"""Deep Multi-Model Benchmark Suite (matching reference academic report standard).

Produces comprehensive cross-model tables from saved Test probability predictions:
1. `tta_and_ensemble_comparison.csv` : Single-view vs 4-view TTA + 4-Model Soft Ensemble (Top-1, Top-3, Macro F1, AUC)
2. `per_class_f1_all_models.csv`     : Per-class F1 across all 4 models + best model per class
3. `pairwise_agreement.csv`          : Pairwise correct/incorrect agreement counts on Test set
4. `high_confidence_errors.csv`      : Error rates at confidence >= 0.80 per model (clinical safety)
5. `top_confusions_<model>.csv`      : Largest directional confusion pairs (+ reverse count) per model
"""

from __future__ import annotations

from itertools import combinations
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    recall_score,
    roc_auc_score,
)

from src.config import CLASS_TO_IDX, CLASSES


def _top_k_acc(y_true: np.ndarray, y_prob: np.ndarray, k: int = 3) -> float:
    topk = np.argsort(y_prob, axis=1)[:, -k:]
    return float(np.mean([yt in row for yt, row in zip(y_true, topk)]))


def _summarize_probs(name: str, mode: str, y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, object]:
    y_pred = np.argmax(y_prob, axis=1)
    n_correct = int((y_pred == y_true).sum())
    n_wrong = int(len(y_true) - n_correct)
    per_rec = recall_score(y_true, y_pred, labels=list(range(len(CLASSES))), average=None, zero_division=0)
    try:
        macro_auc = float(roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro"))
    except ValueError:
        macro_auc = float("nan")

    return {
        "Model": name,
        "Mode": mode,
        "Top1_Acc": round(float(accuracy_score(y_true, y_pred)), 4),
        "Top3_Acc": round(_top_k_acc(y_true, y_prob, k=3), 4),
        "Macro_Recall": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "Macro_F1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "Macro_AUC": round(macro_auc, 4),
        "Rec_mel": round(float(per_rec[CLASS_TO_IDX["mel"]]), 4),
        "Rec_scc": round(float(per_rec[CLASS_TO_IDX["scc"]]), 4),
        "Correct_Wrong": f"{n_correct} / {n_wrong}",
    }


def export_top_confusions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    save_csv: Path,
    top_n: int = 10,
) -> pd.DataFrame:
    """Export top directional misclassification pairs with reverse confusion counts."""
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASSES))))
    rows = []
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            if i != j and cm[i, j] > 0:
                rows.append(
                    {
                        "True_Class": CLASSES[i],
                        "Predicted_Class": CLASSES[j],
                        "Count": int(cm[i, j]),
                        "Reverse_Count": int(cm[j, i]),
                        "Pct_of_True": round(100.0 * cm[i, j] / max(cm[i, :].sum(), 1), 2),
                    }
                )
    df = pd.DataFrame(rows).sort_values("Count", ascending=False).head(top_n).reset_index(drop=True)
    df.to_csv(save_csv, index=False)
    return df


def run_deep_benchmark(
    y_true: np.ndarray,
    single_probs: Dict[str, np.ndarray],
    tta_probs: Dict[str, np.ndarray],
    output_dir: Path,
) -> Dict[str, pd.DataFrame]:
    """Generate all cross-model benchmark CSV tables matching the reference academic report."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_names = list(single_probs.keys())

    # 1. Single-view vs 4-view TTA + 4-Model Soft-Voting Ensemble
    tta_rows: List[Dict[str, object]] = []
    for name in model_names:
        tta_rows.append(_summarize_probs(name, "Single-view", y_true, single_probs[name]))
        if name in tta_probs:
            tta_rows.append(_summarize_probs(name, "4-view TTA", y_true, tta_probs[name]))

    # Soft-Voting Ensemble across all models (Single-view and TTA)
    ens_single = np.mean([single_probs[m] for m in model_names], axis=0)
    tta_rows.append(_summarize_probs("Ensemble_4Models", "Single-view", y_true, ens_single))
    if all(m in tta_probs for m in model_names):
        ens_tta = np.mean([tta_probs[m] for m in model_names], axis=0)
        tta_rows.append(_summarize_probs("Ensemble_4Models", "4-view TTA", y_true, ens_tta))

    tta_df = pd.DataFrame(tta_rows)
    tta_df.to_csv(output_dir / "tta_and_ensemble_comparison.csv", index=False)

    # 2. Per-class F1-score comparison across all models (using best available probs: TTA if present else single)
    per_cls_data: Dict[str, List[object]] = {"Class": CLASSES}
    for name in model_names:
        probs = tta_probs.get(name, single_probs[name])
        f1s = f1_score(y_true, np.argmax(probs, axis=1), labels=list(range(len(CLASSES))), average=None, zero_division=0)
        per_cls_data[name] = [round(float(v), 4) for v in f1s]

    per_cls_df = pd.DataFrame(per_cls_data)
    per_cls_df["Best_Model"] = per_cls_df[model_names].idxmax(axis=1)
    per_cls_df.to_csv(output_dir / "per_class_f1_all_models.csv", index=False)

    # 3. Pairwise Agreement on Test set
    pair_rows = []
    for m_a, m_b in combinations(model_names, 2):
        ok_a = np.argmax(single_probs[m_a], axis=1) == y_true
        ok_b = np.argmax(single_probs[m_b], axis=1) == y_true
        pair_rows.append(
            {
                "Pair": f"{m_a} vs {m_b}",
                "Both_Correct": int((ok_a & ok_b).sum()),
                "Only_A_Correct": int((ok_a & ~ok_b).sum()),
                "Only_B_Correct": int((~ok_a & ok_b).sum()),
                "Both_Wrong": int((~ok_a & ~ok_b).sum()),
            }
        )
    pair_df = pd.DataFrame(pair_rows)
    pair_df.to_csv(output_dir / "pairwise_agreement.csv", index=False)

    # 4. High-Confidence Error Analysis (Confidence >= 0.80)
    conf_rows = []
    for name in model_names:
        probs = single_probs[name]
        conf = np.max(probs, axis=1)
        preds = np.argmax(probs, axis=1)
        mask = conf >= 0.80
        n_total = int(mask.sum())
        n_right = int(((preds == y_true) & mask).sum())
        n_err = int(n_total - n_right)
        conf_rows.append(
            {
                "Model": name,
                "Conf_Ge_0.80_Total": n_total,
                "Correct": n_right,
                "Wrong": n_err,
                "Error_Rate_Pct": round(100.0 * n_err / max(n_total, 1), 2),
            }
        )
        # Also export top confusion pairs per model
        export_top_confusions(y_true, preds, output_dir / f"top_confusions_{name}.csv")

    conf_df = pd.DataFrame(conf_rows)
    conf_df.to_csv(output_dir / "high_confidence_errors.csv", index=False)

    return {
        "tta_ensemble": tta_df,
        "per_class_f1": per_cls_df,
        "pairwise": pair_df,
        "high_conf": conf_df,
    }

