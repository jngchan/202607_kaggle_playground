from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import balanced_accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder


TARGET = "health_condition"
ID_COL = "id"
RANDOM_STATE = 42
N_SPLITS = 5


NUMERIC_COLS = [
    "sleep_duration",
    "heart_rate",
    "bmi",
    "calorie_expenditure",
    "step_count",
    "exercise_duration",
    "water_intake",
]

CATEGORICAL_COLS = [
    "diet_type",
    "stress_level",
    "sleep_quality",
    "physical_activity_level",
    "smoking_alcohol",
    "gender",
]


def find_data_dir() -> Path:
    candidates = [
        Path("data"),
        Path("/kaggle/input/predicting-student-health-risk"),
    ]
    for path in candidates:
        if (path / "train.csv").exists() and (path / "test.csv").exists():
            return path

    kaggle_root = Path("/kaggle/input")
    if kaggle_root.exists():
        for path in kaggle_root.rglob("train.csv"):
            data_dir = path.parent
            if (data_dir / "test.csv").exists():
                return data_dir

    raise FileNotFoundError("Could not find train.csv and test.csv.")


def add_domain_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    eps = 1e-3

    df["sleep_debt"] = 7.0 - df["sleep_duration"]
    df["sleep_debt_abs"] = (df["sleep_duration"] - 7.0).abs()
    df["hydration_per_exercise_min"] = df["water_intake"] / (df["exercise_duration"] + 1.0)
    df["steps_per_exercise_min"] = df["step_count"] / (df["exercise_duration"] + 1.0)
    df["calories_per_exercise_min"] = df["calorie_expenditure"] / (df["exercise_duration"] + 1.0)
    df["calories_per_step"] = df["calorie_expenditure"] / (df["step_count"] + 1.0)
    df["activity_sleep_ratio"] = df["exercise_duration"] / (df["sleep_duration"] + eps)
    df["hydration_sleep_ratio"] = df["water_intake"] / (df["sleep_duration"] + eps)
    df["heart_rate_bmi_interaction"] = df["heart_rate"] * df["bmi"]
    df["heart_rate_per_sleep_hour"] = df["heart_rate"] / (df["sleep_duration"] + eps)

    df["bmi_category"] = pd.cut(
        df["bmi"],
        bins=[-np.inf, 18.5, 25.0, 30.0, np.inf],
        labels=["underweight", "normal", "overweight", "obese"],
    ).astype("object")

    stress_map = {"low": 0, "medium": 1, "high": 2}
    sleep_quality_map = {"poor": 0, "average": 1, "good": 2}
    activity_map = {"sedentary": 0, "moderate": 1, "active": 2}
    smoking_map = {"no": 0, "occasional": 1, "yes": 2}

    df["stress_level_ord"] = df["stress_level"].map(stress_map)
    df["sleep_quality_ord"] = df["sleep_quality"].map(sleep_quality_map)
    df["physical_activity_level_ord"] = df["physical_activity_level"].map(activity_map)
    df["smoking_alcohol_ord"] = df["smoking_alcohol"].map(smoking_map)

    df["recovery_balance"] = (
        df["sleep_quality_ord"]
        + df["physical_activity_level_ord"]
        - df["stress_level_ord"]
    )
    df["habit_risk_score"] = df["stress_level_ord"] + df["smoking_alcohol_ord"]

    return df


def fit_preprocess(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    train_processed = train_df.copy()
    test_processed = test_df.copy()

    for col in NUMERIC_COLS + CATEGORICAL_COLS:
        if train_processed[col].isna().any() or test_processed[col].isna().any():
            missing_flag_col = f"{col}_missing"
            train_processed[missing_flag_col] = train_processed[col].isna().astype("int8")
            test_processed[missing_flag_col] = test_processed[col].isna().astype("int8")

    numeric_fill_values = train_processed[NUMERIC_COLS].median()
    train_processed[NUMERIC_COLS] = train_processed[NUMERIC_COLS].fillna(numeric_fill_values)
    test_processed[NUMERIC_COLS] = test_processed[NUMERIC_COLS].fillna(numeric_fill_values)

    categorical_fill_value = "Missing"
    train_processed[CATEGORICAL_COLS] = train_processed[CATEGORICAL_COLS].fillna(categorical_fill_value)
    test_processed[CATEGORICAL_COLS] = test_processed[CATEGORICAL_COLS].fillna(categorical_fill_value)

    train_processed = add_domain_features(train_processed)
    test_processed = add_domain_features(test_processed)

    engineered_categorical = ["bmi_category"]
    categorical_features = CATEGORICAL_COLS + engineered_categorical
    for col in categorical_features:
        train_processed[col] = train_processed[col].fillna(categorical_fill_value).astype("category")
        test_processed[col] = test_processed[col].fillna(categorical_fill_value).astype("category")

    feature_cols = [c for c in train_processed.columns if c not in [TARGET, ID_COL]]

    artifacts = {
        "feature_cols": feature_cols,
        "categorical_features": categorical_features,
        "numeric_fill_values": numeric_fill_values,
        "categorical_fill_value": categorical_fill_value,
    }
    return train_processed, test_processed, artifacts


def build_class_weights(y: pd.Series, class_names: list[str]) -> list[float]:
    class_counts = y.value_counts().sort_index()
    class_weight_map = (len(y) / (len(class_counts) * class_counts)).to_dict()
    return [class_weight_map[name] for name in class_names]


def run_catboost_cv(
    X: pd.DataFrame,
    y_encoded: np.ndarray,
    X_test: pd.DataFrame,
    cat_feature_indices: list[int],
    class_weights: list[float],
) -> dict:
    splitter = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)

    oof_pred = np.zeros(len(X), dtype=int)
    oof_proba = np.zeros((len(X), len(class_weights)), dtype=float)
    test_proba = np.zeros((len(X_test), len(class_weights)), dtype=float)
    fold_scores = []

    for fold, (train_idx, valid_idx) in enumerate(splitter.split(X, y_encoded), start=1):
        X_train = X.iloc[train_idx].copy()
        X_valid = X.iloc[valid_idx].copy()
        y_train = y_encoded[train_idx]
        y_valid = y_encoded[valid_idx]

        model = CatBoostClassifier(
            loss_function="MultiClass",
            eval_metric="TotalF1",
            iterations=2000,
            learning_rate=0.05,
            depth=7,
            l2_leaf_reg=5.0,
            random_strength=1.0,
            bagging_temperature=1.0,
            class_weights=class_weights,
            random_seed=RANDOM_STATE,
            verbose=200,
        )

        model.fit(
            X_train,
            y_train,
            cat_features=cat_feature_indices,
            eval_set=(X_valid, y_valid),
            use_best_model=True,
            early_stopping_rounds=200,
        )

        valid_proba = model.predict_proba(X_valid)
        valid_pred = valid_proba.argmax(axis=1)
        score = balanced_accuracy_score(y_valid, valid_pred)

        oof_pred[valid_idx] = valid_pred
        oof_proba[valid_idx] = valid_proba
        test_proba += model.predict_proba(X_test) / N_SPLITS
        fold_scores.append(score)

        print(f"CatBoost fold {fold}: balanced_accuracy={score:.6f}")

    overall_score = balanced_accuracy_score(y_encoded, oof_pred)
    print(f"CatBoost CV mean: {np.mean(fold_scores):.6f}")
    print(f"CatBoost CV std:  {np.std(fold_scores):.6f}")
    print(f"CatBoost OOF:     {overall_score:.6f}")

    return {
        "fold_scores": fold_scores,
        "oof_pred": oof_pred,
        "oof_proba": oof_proba,
        "test_proba": test_proba,
        "overall_score": overall_score,
    }


def main() -> None:
    data_dir = find_data_dir()
    print(f"Using data directory: {data_dir}")

    train_df = pd.read_csv(data_dir / "train.csv")
    test_df = pd.read_csv(data_dir / "test.csv")
    print("train shape:", train_df.shape)
    print("test shape:", test_df.shape)

    train_processed, test_processed, artifacts = fit_preprocess(train_df, test_df)

    X = train_processed[artifacts["feature_cols"]].copy()
    X_test = test_processed[artifacts["feature_cols"]].copy()
    y = train_processed[TARGET].copy()

    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)
    class_names = list(label_encoder.classes_)

    cat_feature_indices = [X.columns.get_loc(col) for col in artifacts["categorical_features"]]
    class_weights = build_class_weights(y, class_names)
    print("classes:", class_names)
    print("class weights:", dict(zip(class_names, class_weights)))

    results = run_catboost_cv(
        X=X,
        y_encoded=y_encoded,
        X_test=X_test,
        cat_feature_indices=cat_feature_indices,
        class_weights=class_weights,
    )

    y_labels = label_encoder.inverse_transform(y_encoded)
    oof_pred_labels = label_encoder.inverse_transform(results["oof_pred"])
    print(classification_report(y_labels, oof_pred_labels, digits=4))

    confusion_df = pd.DataFrame(
        confusion_matrix(y_labels, oof_pred_labels, labels=class_names),
        index=[f"true_{name}" for name in class_names],
        columns=[f"pred_{name}" for name in class_names],
    )
    print(confusion_df)

    final_test_pred = label_encoder.inverse_transform(results["test_proba"].argmax(axis=1))
    submission_df = pd.DataFrame({
        ID_COL: test_df[ID_COL],
        TARGET: final_test_pred,
    })
    submission_df.to_csv("submission.csv", index=False)
    print("saved: submission.csv")
    print(submission_df[TARGET].value_counts(normalize=True).rename("prediction_ratio"))


if __name__ == "__main__":
    main()
