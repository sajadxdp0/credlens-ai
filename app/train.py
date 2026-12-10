"""Training pipeline: generate -> split -> compare -> calibrate -> choose
threshold by business cost -> evaluate once on test -> fairness slices ->
save JSON-serialisable bundle + metrics. Run: ``python -m app.train``.

Evaluation discipline (the part interviewers probe):
- stratified train/val/test; test is touched exactly once, after selection;
- model selection on VALIDATION PR-AUC (appropriate under imbalance);
- threshold chosen on validation by minimising expected lending cost
  (FN = missed default costs 8x an FP = declined good applicant);
- probability calibration (Platt) fitted on validation;
- all headline numbers in reports/MODEL_CARD.md come from this run.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data_gen import generate
from .fairness import slice_metrics
from .features import MODEL_CATEGORICAL, MODEL_FEATURES, MODEL_NUMERIC, TARGET, add_features
from .model_core import BUNDLE_VERSION, calibrated_probs, fit_calibrator

FN_COST, FP_COST = 8.0, 1.0


def make_preprocessor() -> ColumnTransformer:
    numeric = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    categorical = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        [
            ("num", numeric, MODEL_NUMERIC),
            ("cat", categorical, MODEL_CATEGORICAL),
        ]
    )


def candidate_models(small: bool = False) -> dict:
    prep = lambda: make_preprocessor()  # noqa: E731
    return {
        "logistic_regression": Pipeline(
            [
                ("prep", prep()),
                ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", C=0.5, random_state=42)),
            ]
        ),
        "random_forest": Pipeline(
            [
                ("prep", prep()),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=80 if small else 300,
                        min_samples_leaf=5,
                        class_weight="balanced_subsample",
                        n_jobs=-1,
                        random_state=42,
                    ),
                ),
            ]
        ),
        "hist_gradient_boosting": Pipeline(
            [
                ("prep", prep()),
                (
                    "clf",
                    HistGradientBoostingClassifier(
                        learning_rate=0.06,
                        max_iter=120 if small else 320,
                        max_leaf_nodes=31,
                        l2_regularization=0.1,
                        random_state=42,
                    ),
                ),
            ]
        ),
    }


def expected_calibration_error(y, p, bins: int = 10) -> float:
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for i in range(bins):
        mask = (p >= edges[i]) & (p < edges[i + 1] if i < bins - 1 else p <= edges[i + 1])
        if mask.sum():
            ece += mask.mean() * abs(y[mask].mean() - p[mask].mean())
    return float(ece)


def evaluate(y, p, threshold: float) -> dict:
    y = np.asarray(y)
    pred = (np.asarray(p) >= threshold).astype(int)
    return {
        "roc_auc": round(float(roc_auc_score(y, p)), 4),
        "pr_auc": round(float(average_precision_score(y, p)), 4),
        "brier": round(float(brier_score_loss(y, p)), 4),
        "ece": round(expected_calibration_error(y, p), 4),
        "f1_at_threshold": round(float(f1_score(y, pred, zero_division=0)), 4),
        "precision_at_threshold": round(float(precision_score(y, pred, zero_division=0)), 4),
        "recall_at_threshold": round(float(recall_score(y, pred, zero_division=0)), 4),
    }


def choose_threshold(y_val, p_val) -> tuple[float, float]:
    best_t, best_cost = 0.5, np.inf
    y_val = np.asarray(y_val)
    for t in np.arange(0.05, 0.651, 0.01):
        pred = (p_val >= t).astype(int)
        fn = int(((pred == 0) & (y_val == 1)).sum())
        fp = int(((pred == 1) & (y_val == 0)).sum())
        cost = (FN_COST * fn + FP_COST * fp) / len(y_val)
        if cost < best_cost:
            best_t, best_cost = float(t), float(cost)
    return round(best_t, 2), round(best_cost, 4)


def train_and_save(
    n: int = 40_000,
    seed: int = 42,
    small: bool = False,
    data_path: str | None = "data/loans.csv",
    model_path: str = "models/model.joblib",
    metrics_path: str = "artifacts/metrics.json",
) -> dict:
    df = add_features(generate(n=n, seed=seed))
    if data_path:
        Path(data_path).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(data_path, index=False)

    train, holdout = train_test_split(df, test_size=0.30, random_state=seed, stratify=df[TARGET])
    val, test = train_test_split(holdout, test_size=0.50, random_state=seed, stratify=holdout[TARGET])
    Xtr, ytr = train[MODEL_FEATURES], train[TARGET].to_numpy()
    Xv, yv = val[MODEL_FEATURES], val[TARGET].to_numpy()
    yt = test[TARGET].to_numpy()  # test features evaluated once via calibrated_probs(bundle, test)

    results, fitted = {}, {}
    for name, model in candidate_models(small=small).items():
        model.fit(Xtr, ytr)
        fitted[name] = model
        results[name] = {
            "validation": evaluate(yv, model.predict_proba(Xv)[:, 1], 0.50),
            "validation_cost_threshold": choose_threshold(yv, model.predict_proba(Xv)[:, 1])[0],
        }
        print(
            f"{name:26s} val PR-AUC={results[name]['validation']['pr_auc']:.4f} "
            f"ROC-AUC={results[name]['validation']['roc_auc']:.4f} "
            f"Brier={results[name]['validation']['brier']:.4f}"
        )

    best_name = max(results, key=lambda k: results[k]["validation"]["pr_auc"])
    best_model = fitted[best_name]

    # Platt calibration on validation, then cost-optimal threshold on the
    # calibrated validation probabilities.
    calibrator = fit_calibrator(best_model.predict_proba(Xv)[:, 1], yv)
    meta = {
        "medians": {c: float(train[c].median()) for c in MODEL_NUMERIC},
        "modes": {c: str(train[c].mode().iloc[0]) for c in MODEL_CATEGORICAL},
        "features": MODEL_FEATURES,
        "train_n": int(len(train)),
    }
    bundle = {
        "model": best_model,
        "calibrator": calibrator,
        "threshold": 0.5,
        "meta": meta,
        "version": BUNDLE_VERSION,
    }
    p_val_cal = calibrated_probs(bundle, val)
    threshold, val_cost = choose_threshold(yv, p_val_cal)
    bundle["threshold"] = threshold

    # Test is evaluated ONCE, here, after every selection decision is frozen.
    p_test = calibrated_probs(bundle, test)
    test_metrics = evaluate(yt, p_test, threshold)
    fairness = slice_metrics(test, p_test, yt, threshold)

    metrics = {
        "chosen_model": best_name,
        "threshold": threshold,
        "cost_matrix": {"false_negative": FN_COST, "false_positive": FP_COST},
        "validation_expected_cost_per_applicant": val_cost,
        "n_train": int(len(train)),
        "n_val": int(len(val)),
        "n_test": int(len(test)),
        "test_prevalence": round(float(yt.mean()), 4),
        "test": test_metrics,
        "candidates_validation": {k: v["validation"] for k, v in results.items()},
        "candidate_thresholds": {k: v["validation_cost_threshold"] for k, v in results.items()},
        "fairness": fairness,
        "seed": seed,
        "n_generated": n,
        "note": "Synthetic demo loan book (see app/data_gen.py). Test set used once, "
        "after selection/calibration.",
    }

    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, model_path)
    Path(metrics_path).parent.mkdir(parents=True, exist_ok=True)
    Path(metrics_path).write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(
        f"\nChosen: {best_name} | threshold={threshold} | TEST PR-AUC={test_metrics['pr_auc']} "
        f"ROC-AUC={test_metrics['roc_auc']} Brier={test_metrics['brier']} ECE={test_metrics['ece']}"
    )
    print(f"Saved -> {model_path} , {metrics_path}")
    return metrics


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Train CredLens credit-risk models")
    ap.add_argument("--n", type=int, default=40_000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--small", action="store_true", help="Reduced estimators for fast CI/tests")
    args = ap.parse_args()
    train_and_save(n=args.n, seed=args.seed, small=args.small)


if __name__ == "__main__":
    main()
