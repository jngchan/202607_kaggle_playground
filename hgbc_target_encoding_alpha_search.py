from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import balanced_accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder, TargetEncoder


warnings.filterwarnings("ignore")

SEED = 42
N_SPLITS = 7
SEEDS = [42, 123, 456]
TARGET = "health_condition"
ID_COL = "id"

ALPHAS = np.round(np.arange(0.80, 1.121, 0.02), 2)

CATEGORICAL_COLS = [
    "diet_type",
    "stress_level",
    "sleep_quality",
    "physical_activity_level",
    "smoking_alcohol",
    "gender",
]

NUMERIC_TE_COLS = [
    "sleep_duration",
    "heart_rate",
    "bmi",
    "calorie_expenditure",
    "step_count",
    "exercise_duration",
    "water_intake",
]

INTERACTION_COLS = ["stress_sleep", "diet_activity", "stress_activity"]


def find_data_dir() -> Path:
    candidates = [
        Path("data"),
        Path("/kaggle/input/competitions/playground-series-s6e7"),
        Path("/kaggle/input/playground-series-s6e7"),
        Path("/kaggle/input/predicting-student-health-risk"),
    ]
    for path in candidates:
        if (path / "train.csv").exists() and (path / "test.csv").exists():
            return path

    kaggle_root = Path("/kaggle/input")
    if kaggle_root.exists():
        for train_path in kaggle_root.rglob("train.csv"):
            data_dir = train_path.parent
            if (data_dir / "test.csv").exists():
                probe = pd.read_csv(train_path, nrows=2)
                if TARGET in probe.columns:
                    return data_dir

    raise FileNotFoundError("Could not find train.csv and test.csv.")


def add_interaction_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["stress_sleep"] = df["stress_level"].astype(str) + "_" + df["sleep_quality"].astype(str)
    df["diet_activity"] = df["diet_type"].astype(str) + "_" + df["physical_activity_level"].astype(str)
    df["stress_activity"] = df["stress_level"].astype(str) + "_" + df["physical_activity_level"].astype(str)
    return df


def prior_correct_proba(proba: np.ndarray, priors: np.ndarray, alpha: float = 1.0) -> np.ndarray:
    corrected = proba / (priors ** alpha)
    corrected = corrected / corrected.sum(axis=1, keepdims=True)
    return corrected


def make_target_encoded_frame(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_valid: pd.DataFrame,
    X_test: pd.DataFrame,
    numeric_cols: list[str],
    n_classes: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    encoder = TargetEncoder(
        target_type="multiclass",
        smooth="auto",
        cv=5,
        random_state=SEED,
    )
    te_col_names = [f"{col}_TE_cls{cls}" for col in numeric_cols for cls in range(n_classes)]

    te_train = pd.DataFrame(
        encoder.fit_transform(X_train[numeric_cols], y_train),
        columns=te_col_names,
        index=X_train.index,
    )
    te_valid = pd.DataFrame(
        encoder.transform(X_valid[numeric_cols]),
        columns=te_col_names,
        index=X_valid.index,
    )
    te_test = pd.DataFrame(
        encoder.transform(X_test[numeric_cols]),
        columns=te_col_names,
        index=X_test.index,
    )

    X_train_out = X_train.drop(columns=numeric_cols).join(te_train)
    X_valid_out = X_valid.drop(columns=numeric_cols).join(te_valid)
    X_test_out = X_test.drop(columns=numeric_cols).join(te_test)
    return X_train_out, X_valid_out, X_test_out


def prepare_data() -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, LabelEncoder, list[str], np.ndarray, pd.DataFrame]:
    data_dir = find_data_dir()
    print("Using data directory:", data_dir)

    train = pd.read_csv(data_dir / "train.csv")
    test = pd.read_csv(data_dir / "test.csv")
    print("train shape:", train.shape)
    print("test shape:", test.shape)

    train_fe = add_interaction_features(train)
    test_fe = add_interaction_features(test)

    categorical_features = CATEGORICAL_COLS + INTERACTION_COLS
    for col in categorical_features:
        train_fe[col] = train_fe[col].astype("category").cat.codes.astype("int16")
        test_fe[col] = test_fe[col].astype("category").cat.codes.astype("int16")

    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(train_fe[TARGET])
    class_names = list(label_encoder.classes_)
    class_priors = np.bincount(y) / len(y)

    print("classes:", class_names)
    print("class priors:", dict(zip(class_names, class_priors.round(5))))

    features = [c for c in train_fe.columns if c not in [ID_COL, TARGET]]
    X_all = train_fe[features].copy()
    X_test_all = test_fe[features].copy()

    return X_all, X_test_all, y, label_encoder, class_names, class_priors, test


def run_hgbc_cv_raw_proba(
    X_all: pd.DataFrame,
    X_test_all: pd.DataFrame,
    y: np.ndarray,
    class_names: list[str],
) -> dict:
    splitter = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

    n_classes = len(class_names)
    oof_raw_proba = np.zeros((len(X_all), n_classes), dtype=float)
    test_raw_proba = np.zeros((len(X_test_all), n_classes), dtype=float)
    categorical_features = CATEGORICAL_COLS + INTERACTION_COLS

    for fold, (train_idx, valid_idx) in enumerate(splitter.split(X_all, y), start=1):
        print(f"\n--- Fold {fold}/{N_SPLITS} ---")

        X_train = X_all.iloc[train_idx].copy()
        y_train = y[train_idx]
        X_valid = X_all.iloc[valid_idx].copy()
        X_test_fold = X_test_all.copy()

        X_train_enc, X_valid_enc, X_test_enc = make_target_encoded_frame(
            X_train=X_train,
            y_train=y_train,
            X_valid=X_valid,
            X_test=X_test_fold,
            numeric_cols=NUMERIC_TE_COLS,
            n_classes=n_classes,
        )

        fold_valid_proba = np.zeros((len(valid_idx), n_classes), dtype=float)
        fold_test_proba = np.zeros((len(X_test_enc), n_classes), dtype=float)

        for seed in SEEDS:
            model = HistGradientBoostingClassifier(
                max_iter=220,
                learning_rate=0.05,
                max_leaf_nodes=63,
                max_depth=None,
                min_samples_leaf=20,
                l2_regularization=0.1,
                early_stopping=False,
                random_state=seed,
                categorical_features=categorical_features,
                verbose=0,
            )
            model.fit(X_train_enc, y_train)
            fold_valid_proba += model.predict_proba(X_valid_enc) / len(SEEDS)
            fold_test_proba += model.predict_proba(X_test_enc) / len(SEEDS)

        oof_raw_proba[valid_idx] = fold_valid_proba
        test_raw_proba += fold_test_proba / N_SPLITS

    return {
        "oof_raw_proba": oof_raw_proba,
        "test_raw_proba": test_raw_proba,
    }


def search_alpha(
    oof_raw_proba: np.ndarray,
    y: np.ndarray,
    class_priors: np.ndarray,
    alphas: np.ndarray,
) -> pd.DataFrame:
    rows = []
    for alpha in alphas:
        corrected = prior_correct_proba(oof_raw_proba, class_priors, alpha=alpha)
        pred = corrected.argmax(axis=1)
        score = balanced_accuracy_score(y, pred)
        rows.append({
            "alpha": alpha,
            "balanced_accuracy": score,
        })
    return pd.DataFrame(rows).sort_values("balanced_accuracy", ascending=False)


def main() -> None:
    X_all, X_test_all, y, label_encoder, class_names, class_priors, test = prepare_data()
    results = run_hgbc_cv_raw_proba(
        X_all=X_all,
        X_test_all=X_test_all,
        y=y,
        class_names=class_names,
    )

    alpha_results = search_alpha(
        oof_raw_proba=results["oof_raw_proba"],
        y=y,
        class_priors=class_priors,
        alphas=ALPHAS,
    )
    print("\nAlpha search results:")
    print(alpha_results.head(20).to_string(index=False))

    best_alpha = float(alpha_results.iloc[0]["alpha"])
    best_score = float(alpha_results.iloc[0]["balanced_accuracy"])
    print(f"\nBest alpha: {best_alpha:.2f}")
    print(f"Best OOF balanced accuracy: {best_score:.6f}")

    oof_corrected = prior_correct_proba(results["oof_raw_proba"], class_priors, alpha=best_alpha)
    oof_pred = oof_corrected.argmax(axis=1)

    y_labels = label_encoder.inverse_transform(y)
    oof_pred_labels = label_encoder.inverse_transform(oof_pred)
    print(classification_report(y_labels, oof_pred_labels, digits=4))

    confusion_df = pd.DataFrame(
        confusion_matrix(y_labels, oof_pred_labels, labels=class_names),
        index=[f"true_{name}" for name in class_names],
        columns=[f"pred_{name}" for name in class_names],
    )
    print(confusion_df)

    test_corrected = prior_correct_proba(results["test_raw_proba"], class_priors, alpha=best_alpha)
    test_pred = test_corrected.argmax(axis=1)
    test_labels = label_encoder.inverse_transform(test_pred)

    submission = pd.DataFrame({
        ID_COL: test[ID_COL],
        TARGET: test_labels,
    })
    submission.to_csv("submission.csv", index=False)

    print("saved: submission.csv")
    print(submission[TARGET].value_counts(normalize=True).rename("prediction_ratio"))


if __name__ == "__main__":
    main()
