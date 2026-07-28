from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import balanced_accuracy_score, classification_report, confusion_matrix, recall_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder, TargetEncoder


warnings.filterwarnings("ignore")

SEED = 42
TARGET = "health_condition"
ID_COL = "id"

N_SPLITS = 7
HGBC_SEEDS = [42, 123, 456]
ALPHAS = np.round(np.arange(0.75, 1.201, 0.005), 3)

USE_LIGHTGBM = True
USE_CATBOOST = True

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

INTERACTION_COLS = [
    "stress_sleep",
    "diet_activity",
    "stress_activity",
    "stress_smoking",
    "sleep_activity",
    "diet_stress",
    "gender_activity",
]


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
    df["stress_smoking"] = df["stress_level"].astype(str) + "_" + df["smoking_alcohol"].astype(str)
    df["sleep_activity"] = df["sleep_quality"].astype(str) + "_" + df["physical_activity_level"].astype(str)
    df["diet_stress"] = df["diet_type"].astype(str) + "_" + df["stress_level"].astype(str)
    df["gender_activity"] = df["gender"].astype(str) + "_" + df["physical_activity_level"].astype(str)
    return df


def encode_categories_joint(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    categorical_features: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_df = train_df.copy()
    test_df = test_df.copy()

    for col in categorical_features:
        combined = pd.concat([train_df[col], test_df[col]], axis=0).astype("category")
        train_df[col] = combined.iloc[: len(train_df)].cat.codes.astype("int16").to_numpy()
        test_df[col] = combined.iloc[len(train_df) :].cat.codes.astype("int16").to_numpy()

    return train_df, test_df


def prior_correct_proba(proba: np.ndarray, priors: np.ndarray, alpha: float) -> np.ndarray:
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


def prepare_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, np.ndarray, LabelEncoder, list[str], np.ndarray, pd.DataFrame]:
    data_dir = find_data_dir()
    print("Using data directory:", data_dir)

    train = pd.read_csv(data_dir / "train.csv")
    test = pd.read_csv(data_dir / "test.csv")
    print("train shape:", train.shape)
    print("test shape:", test.shape)

    train_fe = add_interaction_features(train)
    test_fe = add_interaction_features(test)

    categorical_features = CATEGORICAL_COLS + INTERACTION_COLS

    train_encoded, test_encoded = encode_categories_joint(train_fe, test_fe, categorical_features)

    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(train_fe[TARGET])
    class_names = list(label_encoder.classes_)
    class_priors = np.bincount(y) / len(y)

    features = [c for c in train_fe.columns if c not in [ID_COL, TARGET]]

    X_encoded = train_encoded[features].copy()
    X_test_encoded = test_encoded[features].copy()

    X_cat = train_fe[features].copy()
    X_test_cat = test_fe[features].copy()
    for col in categorical_features:
        X_cat[col] = X_cat[col].fillna("MISSING").astype(str)
        X_test_cat[col] = X_test_cat[col].fillna("MISSING").astype(str)

    print("classes:", class_names)
    print("class priors:", dict(zip(class_names, class_priors.round(5))))
    print("categorical features:", categorical_features)

    return X_encoded, X_test_encoded, X_cat, X_test_cat, y, label_encoder, class_names, class_priors, test


def evaluate_raw_model(name: str, oof_raw: np.ndarray, y: np.ndarray, priors: np.ndarray) -> dict:
    rows = []
    for alpha in ALPHAS:
        pred = prior_correct_proba(oof_raw, priors, alpha).argmax(axis=1)
        rows.append({
            "model": name,
            "alpha": alpha,
            "balanced_accuracy": balanced_accuracy_score(y, pred),
        })
    best = pd.DataFrame(rows).sort_values("balanced_accuracy", ascending=False).iloc[0].to_dict()
    print(f"{name} best alpha={best['alpha']:.3f}, OOF={best['balanced_accuracy']:.6f}")
    return best


def run_hgbc(
    X_all: pd.DataFrame,
    X_test_all: pd.DataFrame,
    y: np.ndarray,
    class_names: list[str],
    splitter: StratifiedKFold,
) -> tuple[np.ndarray, np.ndarray]:
    print("\n================ HGBC ================")
    n_classes = len(class_names)
    oof_raw = np.zeros((len(X_all), n_classes), dtype=float)
    test_raw = np.zeros((len(X_test_all), n_classes), dtype=float)
    categorical_features = CATEGORICAL_COLS + INTERACTION_COLS

    for fold, (train_idx, valid_idx) in enumerate(splitter.split(X_all, y), start=1):
        print(f"\n[HGBC] Fold {fold}/{N_SPLITS}")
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

        fold_valid = np.zeros((len(valid_idx), n_classes), dtype=float)
        fold_test = np.zeros((len(X_test_enc), n_classes), dtype=float)

        for seed in HGBC_SEEDS:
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
            fold_valid += model.predict_proba(X_valid_enc) / len(HGBC_SEEDS)
            fold_test += model.predict_proba(X_test_enc) / len(HGBC_SEEDS)
            print(f"[HGBC] seed {seed} done")

        oof_raw[valid_idx] = fold_valid
        test_raw += fold_test / N_SPLITS

    return oof_raw, test_raw


def run_lightgbm(
    X_all: pd.DataFrame,
    X_test_all: pd.DataFrame,
    y: np.ndarray,
    class_names: list[str],
    splitter: StratifiedKFold,
) -> tuple[np.ndarray, np.ndarray]:
    print("\n================ LightGBM ================")
    import lightgbm as lgb

    n_classes = len(class_names)
    oof_raw = np.zeros((len(X_all), n_classes), dtype=float)
    test_raw = np.zeros((len(X_test_all), n_classes), dtype=float)
    categorical_features = CATEGORICAL_COLS + INTERACTION_COLS

    X_lgb = X_all.copy()
    X_test_lgb = X_test_all.copy()
    for col in categorical_features:
        X_lgb[col] = X_lgb[col].astype("category")
        X_test_lgb[col] = X_test_lgb[col].astype("category")

    for fold, (train_idx, valid_idx) in enumerate(splitter.split(X_lgb, y), start=1):
        print(f"\n[LightGBM] Fold {fold}/{N_SPLITS}")
        X_train = X_lgb.iloc[train_idx].copy()
        X_valid = X_lgb.iloc[valid_idx].copy()
        y_train = y[train_idx]
        y_valid = y[valid_idx]

        model = lgb.LGBMClassifier(
            objective="multiclass",
            num_class=n_classes,
            n_estimators=5000,
            learning_rate=0.05,
            num_leaves=128,
            subsample=0.85,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            random_state=SEED,
            class_weight=None,
            verbosity=-1,
        )
        model.fit(
            X_train,
            y_train,
            categorical_feature=categorical_features,
            eval_set=[(X_valid, y_valid)],
            callbacks=[
                lgb.early_stopping(80, verbose=False),
                lgb.log_evaluation(0),
            ],
        )

        oof_raw[valid_idx] = model.predict_proba(X_valid)
        test_raw += model.predict_proba(X_test_lgb) / N_SPLITS
        print(f"[LightGBM] best_iteration={model.best_iteration_}")

    return oof_raw, test_raw


def run_catboost(
    X_all: pd.DataFrame,
    X_test_all: pd.DataFrame,
    y: np.ndarray,
    class_names: list[str],
    splitter: StratifiedKFold,
) -> tuple[np.ndarray, np.ndarray]:
    print("\n================ CatBoost ================")
    from catboost import CatBoostClassifier

    n_classes = len(class_names)
    oof_raw = np.zeros((len(X_all), n_classes), dtype=float)
    test_raw = np.zeros((len(X_test_all), n_classes), dtype=float)
    categorical_features = CATEGORICAL_COLS + INTERACTION_COLS

    for fold, (train_idx, valid_idx) in enumerate(splitter.split(X_all, y), start=1):
        print(f"\n[CatBoost] Fold {fold}/{N_SPLITS}")
        X_train = X_all.iloc[train_idx].copy()
        X_valid = X_all.iloc[valid_idx].copy()
        y_train = y[train_idx]
        y_valid = y[valid_idx]

        model = CatBoostClassifier(
            loss_function="MultiClass",
            eval_metric="MultiClass",
            iterations=1600,
            learning_rate=0.05,
            depth=8,
            l2_leaf_reg=7.0,
            random_strength=0.35,
            bootstrap_type="Bernoulli",
            subsample=0.85,
            random_seed=SEED,
            allow_writing_files=False,
            verbose=200,
        )
        model.fit(
            X_train,
            y_train,
            cat_features=categorical_features,
            eval_set=(X_valid, y_valid),
            use_best_model=True,
            early_stopping_rounds=100,
        )

        oof_raw[valid_idx] = model.predict_proba(X_valid)
        test_raw += model.predict_proba(X_test_all) / N_SPLITS
        print(f"[CatBoost] best_iteration={model.get_best_iteration()}")

    return oof_raw, test_raw


def build_weight_grid(model_names: list[str]) -> list[dict[str, float]]:
    if model_names == ["hgbc"]:
        return [{"hgbc": 1.0}]

    grid = []
    if "hgbc" in model_names and "lgbm" in model_names and "catboost" in model_names:
        for h in np.arange(0.45, 0.86, 0.05):
            for l in np.arange(0.05, 0.46, 0.05):
                c = 1.0 - h - l
                if 0.0 <= c <= 0.45:
                    grid.append({"hgbc": round(h, 2), "lgbm": round(l, 2), "catboost": round(c, 2)})
    elif "hgbc" in model_names and "lgbm" in model_names:
        for h in np.arange(0.50, 1.01, 0.05):
            grid.append({"hgbc": round(h, 2), "lgbm": round(1.0 - h, 2)})
    elif "hgbc" in model_names and "catboost" in model_names:
        for h in np.arange(0.50, 1.01, 0.05):
            grid.append({"hgbc": round(h, 2), "catboost": round(1.0 - h, 2)})
    else:
        for name in model_names:
            grid.append({n: 1.0 if n == name else 0.0 for n in model_names})

    for name in model_names:
        grid.append({n: 1.0 if n == name else 0.0 for n in model_names})

    # Remove duplicate dictionaries while preserving order.
    seen = set()
    unique = []
    for weights in grid:
        key = tuple((name, weights.get(name, 0.0)) for name in sorted(model_names))
        if key not in seen:
            seen.add(key)
            unique.append(weights)
    return unique


def weighted_sum(probas: dict[str, np.ndarray], weights: dict[str, float]) -> np.ndarray:
    out = None
    for name, weight in weights.items():
        if weight == 0:
            continue
        out = probas[name] * weight if out is None else out + probas[name] * weight
    return out


def search_blend(
    oof_probas: dict[str, np.ndarray],
    y: np.ndarray,
    priors: np.ndarray,
    class_names: list[str],
) -> pd.DataFrame:
    model_names = list(oof_probas)
    rows = []
    for weights in build_weight_grid(model_names):
        blend = weighted_sum(oof_probas, weights)
        for alpha in ALPHAS:
            pred = prior_correct_proba(blend, priors, alpha).argmax(axis=1)
            recalls = recall_score(y, pred, labels=np.arange(len(class_names)), average=None)
            row = {
                "balanced_accuracy": balanced_accuracy_score(y, pred),
                "alpha": alpha,
            }
            for name in model_names:
                row[f"w_{name}"] = weights.get(name, 0.0)
            for class_name, recall in zip(class_names, recalls):
                row[f"{class_name}_recall"] = recall
            rows.append(row)
    return pd.DataFrame(rows).sort_values("balanced_accuracy", ascending=False)


def main() -> None:
    (
        X_encoded,
        X_test_encoded,
        X_cat,
        X_test_cat,
        y,
        label_encoder,
        class_names,
        class_priors,
        test,
    ) = prepare_data()

    splitter = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    oof_probas = {}
    test_probas = {}

    hgbc_oof, hgbc_test = run_hgbc(X_encoded, X_test_encoded, y, class_names, splitter)
    oof_probas["hgbc"] = hgbc_oof
    test_probas["hgbc"] = hgbc_test
    evaluate_raw_model("hgbc", hgbc_oof, y, class_priors)

    if USE_LIGHTGBM:
        lgb_oof, lgb_test = run_lightgbm(X_encoded, X_test_encoded, y, class_names, splitter)
        oof_probas["lgbm"] = lgb_oof
        test_probas["lgbm"] = lgb_test
        evaluate_raw_model("lgbm", lgb_oof, y, class_priors)

    if USE_CATBOOST:
        cb_oof, cb_test = run_catboost(X_cat, X_test_cat, y, class_names, splitter)
        oof_probas["catboost"] = cb_oof
        test_probas["catboost"] = cb_test
        evaluate_raw_model("catboost", cb_oof, y, class_priors)

    blend_results = search_blend(oof_probas, y, class_priors, class_names)
    blend_results.to_csv("blend_search_results.csv", index=False)
    print("\nBest blend candidates:")
    print(blend_results.head(30).to_string(index=False))

    best = blend_results.iloc[0]
    best_alpha = float(best["alpha"])
    model_names = list(oof_probas)
    best_weights = {name: float(best[f"w_{name}"]) for name in model_names}
    print("\nSelected blend:")
    print("alpha:", best_alpha)
    print("weights:", best_weights)
    print("OOF balanced accuracy:", float(best["balanced_accuracy"]))

    final_oof_raw = weighted_sum(oof_probas, best_weights)
    final_oof_pred = prior_correct_proba(final_oof_raw, class_priors, best_alpha).argmax(axis=1)
    y_labels = label_encoder.inverse_transform(y)
    oof_labels = label_encoder.inverse_transform(final_oof_pred)

    print(classification_report(y_labels, oof_labels, digits=4))
    confusion_df = pd.DataFrame(
        confusion_matrix(y_labels, oof_labels, labels=class_names),
        index=[f"true_{name}" for name in class_names],
        columns=[f"pred_{name}" for name in class_names],
    )
    print(confusion_df)

    final_test_raw = weighted_sum(test_probas, best_weights)
    final_test_pred = prior_correct_proba(final_test_raw, class_priors, best_alpha).argmax(axis=1)
    final_test_labels = label_encoder.inverse_transform(final_test_pred)

    submission = pd.DataFrame({
        ID_COL: test[ID_COL],
        TARGET: final_test_labels,
    })
    submission.to_csv("submission.csv", index=False)

    print("saved: submission.csv")
    print("saved: blend_search_results.csv")
    print(submission[TARGET].value_counts(normalize=True).rename("prediction_ratio"))


if __name__ == "__main__":
    main()
