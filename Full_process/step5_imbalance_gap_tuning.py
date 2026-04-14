"""
Step 5: reduce overfitting gap with stronger validation and imbalance handling.

This script runs:
- Stratified cross-validation (train-test style gap reduction)
- Tree-model imbalance strategies centered on training-fold sample weights
- Updated regularization parameters for tree models
- One script output file: step5_imbalance_results_supervisor_v1.csv
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from imblearn.over_sampling import RandomOverSampler
from imblearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, TensorDataset
from xgboost import XGBClassifier

from lightgbm import LGBMClassifier

warnings.filterwarnings("ignore")


RANDOM_STATE = 42
CV_SPLITS = 5
TRAIN_TARGET = "y_encoded"
DISPLAY_TARGET = "final_tier"
TREE_DATA = "step3_features_tree_supervisor_v1.csv"
LINEAR_DATA = "step3_features_linear_nn_supervisor_v1.csv"
OUTPUT_CSV = "step5_imbalance_results_supervisor_v1.csv"


@dataclass
class CVResult:
    dataset: str
    model: str
    strategy: str
    split_type: str
    accuracy_train: float
    f1_macro_train: float
    bal_acc_train: float
    accuracy_val: float
    f1_macro_val: float
    bal_acc_val: float
    accuracy_gap: float
    f1_macro_gap: float
    bal_acc_gap: float


def calc_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1_macro": f1_score(y_true, y_pred, average="macro"),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
    }


def build_tree_model(model_name: str, random_state: int = RANDOM_STATE):
    if model_name == "RandomForest":
        return RandomForestClassifier(
            n_estimators=500,
            max_depth=12,
            min_samples_split=8,
            min_samples_leaf=4,
            max_features="sqrt",
            random_state=random_state,
            n_jobs=1,
        )
    if model_name == "XGBoost":
        return XGBClassifier(
            n_estimators=300,
            max_depth=7,
            learning_rate=0.03,
            subsample=0.85,
            colsample_bytree=0.85,
            objective="multi:softprob",
            num_class=3,
            reg_alpha=0.4,
            reg_lambda=2.0,
            min_child_weight=3.0,
            max_delta_step=0,
            random_state=random_state,
            n_jobs=1,
            verbosity=0,
            eval_metric="mlogloss",
        )
    if model_name == "LightGBM":
        return LGBMClassifier(
            n_estimators=500,
            learning_rate=0.04,
            num_leaves=31,
            max_depth=-1,
            min_child_samples=35,
            subsample=0.85,
            colsample_bytree=0.85,
            objective="multiclass",
            num_class=3,
            reg_alpha=0.05,
            reg_lambda=1.0,
            random_state=random_state,
            n_jobs=1,
        )
    raise ValueError(f"Unknown model: {model_name}")


def build_weight_map(y: pd.Series) -> Dict[int, float]:
    classes = np.sort(y.unique())
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y)
    return {int(c): float(w) for c, w in zip(classes, weights)}


def build_sample_weight_vector(y: pd.Series) -> np.ndarray:
    y_series = pd.Series(pd.to_numeric(y, errors="coerce").astype(int))
    weight_map = build_weight_map(y_series)
    return y_series.map(weight_map).to_numpy(dtype=float)


def ensure_y_encoded_column(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if TRAIN_TARGET not in df.columns:
        if DISPLAY_TARGET not in df.columns:
            raise ValueError(f"Dataset must contain `{TRAIN_TARGET}` or `{DISPLAY_TARGET}`")
        df[TRAIN_TARGET] = pd.to_numeric(df[DISPLAY_TARGET], errors="coerce").astype(int) - 1

    df[TRAIN_TARGET] = pd.to_numeric(df[TRAIN_TARGET], errors="coerce").astype(int)
    valid_labels = set(df[TRAIN_TARGET].dropna().unique().tolist())
    if not valid_labels.issubset({0, 1, 2}):
        raise ValueError(f"`{TRAIN_TARGET}` must contain only 0, 1, 2. Found: {sorted(valid_labels)}")
    return df


def describe_class_distribution(y: pd.Series) -> pd.DataFrame:
    y_series = pd.Series(pd.to_numeric(y, errors="coerce").astype(int), name=TRAIN_TARGET)
    counts = y_series.value_counts().sort_index().reindex([0, 1, 2], fill_value=0)
    proportions = (
        y_series.value_counts(normalize=True)
        .sort_index()
        .reindex([0, 1, 2], fill_value=0.0)
        .round(4)
    )
    return pd.DataFrame({"count": counts.astype(int), "proportion": proportions})


def print_class_distribution(label: str, y: pd.Series) -> None:
    print(f"{label} class distribution ({TRAIN_TARGET}):")
    print(describe_class_distribution(y))


def print_stratified_cv_check(label: str, y: pd.Series, cv_splits: int = CV_SPLITS) -> None:
    y_series = pd.Series(pd.to_numeric(y, errors="coerce").astype(int)).reset_index(drop=True)
    print_class_distribution(f"{label} full dataset", y_series)

    skf = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=RANDOM_STATE)
    dummy_X = np.zeros(len(y_series))
    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(dummy_X, y_series), start=1):
        print_class_distribution(f"{label} fold {fold_idx} train", y_series.iloc[train_idx])
        print_class_distribution(f"{label} fold {fold_idx} validation", y_series.iloc[val_idx])


def evaluate_with_cv_tree(
    X: pd.DataFrame,
    y: pd.Series,
    model_name: str,
    strategy: str,
    cv_splits: int = CV_SPLITS,
) -> CVResult:
    """
    strategy in: no_balance, sample_weight, random_oversample (experimental)
    """
    X = X.reset_index(drop=True)
    y = y.reset_index(drop=True)
    y0 = pd.to_numeric(y, errors="coerce").astype(int)
    cat_cols = X.select_dtypes(include=["object"]).columns.tolist()
    num_cols = [c for c in X.columns if c not in cat_cols]

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ],
        remainder="passthrough",
    )

    skf = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=RANDOM_STATE)
    train_scores = []
    val_scores = []

    for train_idx, val_idx in skf.split(X, y0):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y0.iloc[train_idx], y0.iloc[val_idx]

        model = build_tree_model(model_name, random_state=RANDOM_STATE)

        steps = [("preprocessor", preprocessor)]
        if strategy == "random_oversample":
            steps.append(("sampler", RandomOverSampler(random_state=RANDOM_STATE)))

        steps.append(("model", model))
        pipe = Pipeline(steps)

        fit_kwargs = {}
        if strategy in {"sample_weight", "class_weight"}:
            fit_kwargs["model__sample_weight"] = build_sample_weight_vector(y_train)

        pipe.fit(X_train, y_train, **fit_kwargs)

        train_pred = pipe.predict(X_train)
        val_pred = pipe.predict(X_val)

        train_scores.append(calc_metrics(y_train.to_numpy(), train_pred))
        val_scores.append(calc_metrics(y_val.to_numpy(), val_pred))

    train_df = pd.DataFrame(train_scores)
    val_df = pd.DataFrame(val_scores)

    acc_train = float(train_df["accuracy"].mean())
    f1_train = float(train_df["f1_macro"].mean())
    bal_train = float(train_df["balanced_accuracy"].mean())
    acc_val = float(val_df["accuracy"].mean())
    f1_val = float(val_df["f1_macro"].mean())
    bal_val = float(val_df["balanced_accuracy"].mean())

    return CVResult(
        dataset=TREE_DATA,
        model=model_name,
        strategy=strategy,
        split_type=f"{cv_splits}-fold stratified CV",
        accuracy_train=acc_train,
        f1_macro_train=f1_train,
        bal_acc_train=bal_train,
        accuracy_val=acc_val,
        f1_macro_val=f1_val,
        bal_acc_val=bal_val,
        accuracy_gap=acc_train - acc_val,
        f1_macro_gap=f1_train - f1_val,
        bal_acc_gap=bal_train - bal_val,
    )


class RankNetSimple(nn.Module):
    def __init__(self, input_dim: int, n_classes: int = 3):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, n_classes),
        )

    def forward(self, x):
        return self.network(x)


def train_epoch(model, loader, criterion, optimizer, device) -> float:
    model.train()
    total_loss = 0.0
    total_rows = 0
    for xb, yb in loader:
        xb = xb.to(device)
        yb = yb.to(device)
        optimizer.zero_grad()
        preds = model(xb)
        loss = criterion(preds, yb)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(xb)
        total_rows += len(xb)
    return total_loss / max(total_rows, 1)


@torch.no_grad()
def eval_epoch(model, loader, criterion, device) -> float:
    model.eval()
    total_loss = 0.0
    total_rows = 0
    for xb, yb in loader:
        xb = xb.to(device)
        yb = yb.to(device)
        preds = model(xb)
        loss = criterion(preds, yb)
        total_loss += loss.item() * len(xb)
        total_rows += len(xb)
    return total_loss / max(total_rows, 1)


@torch.no_grad()
def predict_proba(model, loader, device) -> np.ndarray:
    model.eval()
    preds = []
    for xb, _ in loader:
        xb = xb.to(device)
        logits = model(xb)
        preds.append(logits.argmax(axis=1).cpu().numpy())
    return np.concatenate(preds, axis=0)


def evaluate_ranknet_cv(
    X: pd.DataFrame,
    y: pd.Series,
    strategy: str,
    cv_splits: int = CV_SPLITS,
    epochs: int = 30,
    patience: int = 5,
    batch_size: int = 256,
    lr: float = 1e-3,
) -> CVResult:
    X = X.reset_index(drop=True)
    y = pd.to_numeric(y, errors="coerce").astype(int).reset_index(drop=True)
    skf = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=RANDOM_STATE)

    train_scores = []
    val_scores = []
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for train_idx, val_idx in skf.split(X, y):
        X_train = X.iloc[train_idx].to_numpy(dtype=np.float32)
        X_val = X.iloc[val_idx].to_numpy(dtype=np.float32)
        y_train = y.iloc[train_idx].to_numpy()
        y_val = y.iloc[val_idx].to_numpy()

        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_val = scaler.transform(X_val)

        if strategy == "random_oversample":
            ros = RandomOverSampler(random_state=RANDOM_STATE)
            X_train, y_train = ros.fit_resample(X_train, y_train)
        elif strategy not in {"no_balance", "class_weight"}:
            raise ValueError(f"Unknown strategy: {strategy}")

        class_weights = compute_class_weight(class_weight="balanced", classes=np.array([0, 1, 2]), y=y_train)
        class_weight_tensor = torch.tensor(class_weights, dtype=torch.float32, device=device)
        criterion = nn.CrossEntropyLoss(weight=class_weight_tensor if strategy == "class_weight" else None)

        model = RankNetSimple(input_dim=X_train.shape[1]).to(device)
        optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

        train_loader = DataLoader(
            TensorDataset(
                torch.from_numpy(X_train),
                torch.from_numpy(y_train),
            ),
            batch_size=batch_size,
            shuffle=True,
        )
        val_loader = DataLoader(
            TensorDataset(
                torch.from_numpy(X_val),
                torch.from_numpy(y_val),
            ),
            batch_size=batch_size,
            shuffle=False,
        )

        best_loss = float("inf")
        best_state = None
        patience_counter = 0

        for _ in range(epochs):
            train_epoch(model, train_loader, criterion, optimizer, device)
            v_loss = eval_epoch(model, val_loader, criterion, device)
            if v_loss < best_loss:
                best_loss = v_loss
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    break

        if best_state is not None:
            model.load_state_dict(best_state)

        # predict on raw (train) and validation
        train_loader_full = DataLoader(
            TensorDataset(
                torch.from_numpy(X_train),
                torch.from_numpy(y_train),
            ),
            batch_size=batch_size,
            shuffle=False,
        )
        train_pred = predict_proba(model, train_loader_full, device)
        val_pred = predict_proba(model, val_loader, device)

        train_scores.append(calc_metrics(y_train, train_pred))
        val_scores.append(calc_metrics(y_val, val_pred))

    train_df = pd.DataFrame(train_scores)
    val_df = pd.DataFrame(val_scores)

    acc_train = float(train_df["accuracy"].mean())
    f1_train = float(train_df["f1_macro"].mean())
    bal_train = float(train_df["balanced_accuracy"].mean())
    acc_val = float(val_df["accuracy"].mean())
    f1_val = float(val_df["f1_macro"].mean())
    bal_val = float(val_df["balanced_accuracy"].mean())

    return CVResult(
        dataset=LINEAR_DATA,
        model="RankNet",
        strategy=strategy,
        split_type=f"{cv_splits}-fold stratified CV",
        accuracy_train=acc_train,
        f1_macro_train=f1_train,
        bal_acc_train=bal_train,
        accuracy_val=acc_val,
        f1_macro_val=f1_val,
        bal_acc_val=bal_val,
        accuracy_gap=acc_train - acc_val,
        f1_macro_gap=f1_train - f1_val,
        bal_acc_gap=bal_train - bal_val,
    )


def run_step5() -> pd.DataFrame:
    tree_df = ensure_y_encoded_column(pd.read_csv(TREE_DATA))
    nn_df = ensure_y_encoded_column(pd.read_csv(LINEAR_DATA))

    tree_drop_cols = [TRAIN_TARGET] + ([DISPLAY_TARGET] if DISPLAY_TARGET in tree_df.columns else [])
    nn_drop_cols = [TRAIN_TARGET] + ([DISPLAY_TARGET] if DISPLAY_TARGET in nn_df.columns else [])

    y_tree = tree_df[TRAIN_TARGET]
    X_tree = tree_df.drop(columns=tree_drop_cols)

    y_nn = nn_df[TRAIN_TARGET]
    X_nn = nn_df.drop(columns=nn_drop_cols)

    print_stratified_cv_check("Tree dataset", y_tree, cv_splits=CV_SPLITS)
    print_stratified_cv_check("RankNet dataset", y_nn, cv_splits=CV_SPLITS)

    rows: List[CVResult] = []
    tree_strategies = ["no_balance", "sample_weight"]
    nn_strategies = ["no_balance", "class_weight"]

    for model_name in ["RandomForest", "XGBoost", "LightGBM"]:
        for strategy in tree_strategies:
            row = evaluate_with_cv_tree(X_tree, y_tree, model_name=model_name, strategy=strategy)
            rows.append(row)
            print(
                f"{model_name:12} | {strategy:16} | val Acc={row.accuracy_val:.4f} | "
                f"val F1={row.f1_macro_val:.4f} | val BA={row.bal_acc_val:.4f} | gap={row.f1_macro_gap:.4f}"
            )

    for strategy in nn_strategies:
        row = evaluate_ranknet_cv(X_nn, y_nn, strategy=strategy)
        rows.append(row)
        print(
            f"{row.model:12} | {row.strategy:16} | val Acc={row.accuracy_val:.4f} | "
            f"val F1={row.f1_macro_val:.4f} | val BA={row.bal_acc_val:.4f} | gap={row.f1_macro_gap:.4f}"
        )

    result_df = pd.DataFrame([r.__dict__ for r in rows])
    result_df = result_df.sort_values(by=["f1_macro_val", "bal_acc_val"], ascending=False)
    result_df.to_csv(OUTPUT_CSV, index=False)
    print(f"\nSaved results to {OUTPUT_CSV}")
    return result_df


if __name__ == "__main__":
    run_step5()
