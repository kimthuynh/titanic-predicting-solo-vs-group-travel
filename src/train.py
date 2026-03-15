import argparse
from pathlib import Path
import pandas as pd
import mlflow
import mlflow.sklearn
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

#import functions from other modules
from src.config import Paths, SplitConfig, ProjectConfig
from src.utils import ensure_dir, save_json
from src.data_prep import load_titanic_csv, add_target_is_alone
from src.features import add_engineered_features, build_xy
from src.split_data import split_train_val_test_future
from src.evaluate import classification_metrics

#A. preprocessing - Handle numeric & categorical features
def build_preprocess(numeric_features, categorical_features) -> ColumnTransformer:
    numeric_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")), #populate missing values with median
        ("scaler", StandardScaler()),
    ])

    categorical_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    #A1. Handle missing values (numeric & categorical) 
    # Features are pulling from features.py
    pre = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric_features),
            ("cat", categorical_pipe, categorical_features),
        ],
        remainder="drop",
    )
    return pre

#B. Visualization - Confusion Matrix
# Log as artifact in MLflow
def plot_confusion_matrix(tn, fp, fn, tp, title: str, out_path: Path) -> None:
    fig, ax = plt.subplots()
    cm = [[tn, fp], [fn, tp]]
    ax.imshow(cm)
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Pred 0", "Pred 1"])
    ax.set_yticklabels(["True 0", "True 1"])
    ax.set_title(title)

    for (i, j), v in [((0,0), tn), ((0,1), fp), ((1,0), fn), ((1,1), tp)]:
        ax.text(j, i, str(int(v)), ha="center", va="center")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)

# C. Main training pipeline
def main():
    # allow to test other feature sets, experiment names, random states
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_csv", type=str, required=True, help="Path to raw Titanic CSV")
    parser.add_argument("--feature_set", type=str, default=ProjectConfig().feature_set, choices=["baseline", "enhanced"])
    parser.add_argument("--experiment_name", type=str, default=ProjectConfig().experiment_name)
    parser.add_argument("--random_state", type=int, default=SplitConfig().random_state)
    args = parser.parse_args()

    paths = Paths()

    #C1. Load configs for splitting datasets, and set experiment names.
    # -->config.py
    split_cfg = SplitConfig(random_state=args.random_state)
    proj_cfg = ProjectConfig(experiment_name=args.experiment_name, feature_set=args.feature_set)

    ensure_dir(paths.data_splits)
    ensure_dir(paths.artifacts)

    #C2 Load csv files + label target
    # --> data_prep.py
    df = load_titanic_csv(args.input_csv)
    df = add_target_is_alone(df)

    #C3. Feature engineering (note: does NOT use SibSp/Parch for features)
    # -->features.py
    df = add_engineered_features(df)

    #C4. Split train/val/test/future datasets
    # --> split_data.py
    train_df, val_df, test_df, future_df = split_train_val_test_future(
        df=df,
        target_col="IsAlone",
        random_state=split_cfg.random_state,
        future_holdout_size=split_cfg.future_holdout_size,
        val_size=split_cfg.val_size,
        test_size=split_cfg.test_size,
    )

    #C5. Save splits into the data folder
    train_path = paths.data_splits / "train.csv"
    val_path = paths.data_splits / "val.csv"
    test_path = paths.data_splits / "test.csv"
    future_path = paths.data_splits / "future_holdout.csv"

    train_df.to_csv(train_path, index=False)
    val_df.to_csv(val_path, index=False)
    test_df.to_csv(test_path, index=False)
    future_df.to_csv(future_path, index=False)

    #C6. Build X/y and preprocessing based on TRAIN columns (to avoid accidental inclusion)
    X_train, y_train, feat_meta = build_xy(train_df, proj_cfg.feature_set)
    X_val, y_val, _ = build_xy(val_df, proj_cfg.feature_set)
    X_test, y_test, _ = build_xy(test_df, proj_cfg.feature_set)
    X_future, y_future, _ = build_xy(future_df, proj_cfg.feature_set)

    preprocess = build_preprocess(feat_meta["numeric_features"], feat_meta["categorical_features"])

    #C7. Candidate models
    candidates = {
        "logreg": LogisticRegression(max_iter=200, class_weight=None),
        "rf": RandomForestClassifier(n_estimators=300, random_state=split_cfg.random_state),
        "gb": GradientBoostingClassifier(random_state=split_cfg.random_state),
    }

    #C8. MLflow setup
    mlflow.set_experiment(proj_cfg.experiment_name)

    #C8. a) Log split + feature metadata as an artifact once per run per model
    base_meta = {
        "problem": proj_cfg.problem_name,
        "target": "IsAlone",
        "feature_set": proj_cfg.feature_set,
        "random_state": split_cfg.random_state,
        "split": {
            "future_holdout_size": split_cfg.future_holdout_size,
            "val_size": split_cfg.val_size,
            "test_size": split_cfg.test_size,
        },
        "features": feat_meta,
        "saved_splits": {
            "train": str(train_path),
            "val": str(val_path),
            "test": str(test_path),
            "future_holdout": str(future_path),
        },
    }
    meta_path = paths.artifacts / "run_metadata.json"
    save_json(base_meta, meta_path)

    #C8. b) for each model: log metrics & artifacts
    for model_name, estimator in candidates.items():
        with mlflow.start_run(run_name=f"{model_name}_{proj_cfg.feature_set}"):

            # Tags/params
            mlflow.set_tag("problem", proj_cfg.problem_name)
            mlflow.set_tag("target", "IsAlone")
            mlflow.set_tag("feature_set", proj_cfg.feature_set)
            mlflow.set_tag("split_strategy", "random_stratified_with_future_holdout")

            mlflow.log_param("model_name", model_name)
            mlflow.log_param("random_state", split_cfg.random_state)

            # Build full pipeline
            clf = Pipeline(steps=[
                ("preprocess", preprocess),
                ("model", estimator),
            ])

            # Fit
            clf.fit(X_train, y_train)

            # Predict probs
            val_prob = clf.predict_proba(X_val)[:, 1]
            test_prob = clf.predict_proba(X_test)[:, 1]
            future_prob = clf.predict_proba(X_future)[:, 1]

            # Metrics (default threshold 0.5; can add threshold tuning later)
            # --> evaluate.py

            val_m = classification_metrics(y_val.values, val_prob, threshold=0.5)
            test_m = classification_metrics(y_test.values, test_prob, threshold=0.5)
            future_m = classification_metrics(y_future.values, future_prob, threshold=0.5)

            # b1) Log metrics with prefixes
            for k, v in val_m.items():
                mlflow.log_metric(f"val_{k}", v)
            for k, v in test_m.items():
                mlflow.log_metric(f"test_{k}", v)
            for k, v in future_m.items():
                mlflow.log_metric(f"future_{k}", v)

            # b2) Log Confusion matrix plots as artifacts
            # set fig names
            cm_val_path = paths.artifacts / f"cm_val_{model_name}.png"
            cm_test_path = paths.artifacts / f"cm_test_{model_name}.png"
            cm_future_path = paths.artifacts / f"cm_future_{model_name}.png"

            # plot + save
            plot_confusion_matrix(
                tn=val_m["tn"], fp=val_m["fp"], fn=val_m["fn"], tp=val_m["tp"],
                title=f"Val Confusion Matrix ({model_name})",
                out_path=cm_val_path
            )
            plot_confusion_matrix(
                tn=test_m["tn"], fp=test_m["fp"], fn=test_m["fn"], tp=test_m["tp"],
                title=f"Test Confusion Matrix ({model_name})",
                out_path=cm_test_path
            )
            plot_confusion_matrix(
                tn=future_m["tn"], fp=future_m["fp"], fn=future_m["fn"], tp=future_m["tp"],
                title=f"Future Holdout Confusion Matrix ({model_name})",
                out_path=cm_future_path
            )
            # log to mlflow
            mlflow.log_artifact(str(cm_val_path))
            mlflow.log_artifact(str(cm_test_path))
            mlflow.log_artifact(str(cm_future_path))

            # c) Log metadata artifact
            # location of the basemeta in json format
            mlflow.log_artifact(str(meta_path))

            # d) Log model (includes preprocessing)
            mlflow.sklearn.log_model(
                sk_model=clf,
                artifact_path="model",  #artifact_path
                registered_model_name=None
            )

            # e) Log primmary metric: 
            mlflow.log_metric("val_primary_f1", val_m["f1"])

if __name__ == "__main__":
    main()
