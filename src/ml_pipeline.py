"""설비 고장 분류 학습·평가·예측 파이프라인 (UI 비의존 순수 로직)."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier, export_text

from src.constants import (
    CATEGORICAL_COLUMN,
    FEATURE_COLUMNS,
    ID_COLUMN,
    LABEL_FAILURE,
    LABEL_NORMAL,
    MODEL_DISPLAY_NAMES,
    MODEL_KEY_DECISION_TREE,
    MODEL_KEY_HIST_GB,
    NUMERIC_COLUMNS,
    POSITIVE_THRESHOLD,
    RANDOM_STATE,
    TARGET_COLUMN,
    TEST_SIZE,
    VALID_PRODUCT_TYPES,
)
from src.validation import check_out_of_range


@dataclass(frozen=True)
class DatasetSummary:
    """학습 데이터 요약 통계."""

    total_rows: int
    normal_count: int
    failure_count: int
    failure_rate: float
    product_type_counts: dict[str, int]
    numeric_stats: pd.DataFrame


@dataclass(frozen=True)
class ModelEvaluation:
    """별도 평가 데이터(20%) 기준 모델 성능 및 기준 모델 비교 결과."""

    model_key: str
    model_name: str
    accuracy: float
    recall_failure: float
    precision_failure: float
    f1_failure: float
    tn: int
    fp: int
    fn: int
    tp: int
    eval_total: int
    eval_normal_count: int
    eval_failure_count: int
    baseline_accuracy: float
    baseline_recall_failure: float
    baseline_precision_failure: float
    baseline_f1_failure: float
    baseline_fn: int
    feature_importances: pd.DataFrame


@dataclass
class TrainingBundle:
    """학습 완료된 모델 묶음, 학습 데이터 기반 범위, 평가 결과."""

    data_signature: str
    train_size: int
    test_size: int
    train_normal_count: int
    train_failure_count: int
    test_normal_count: int
    test_failure_count: int
    feature_bounds: dict[str, tuple[float, float]]
    pipelines: dict[str, Pipeline]
    evaluations: dict[str, ModelEvaluation]
    tree_rules_text: str
    encoded_feature_names: list[str]


def compute_dataframe_signature(df: pd.DataFrame, source_label: str = "") -> str:
    """학습/예측 데이터 변경 여부를 감지하기 위한 내용 해시를 생성한다."""
    hasher = hashlib.sha256()
    hasher.update(source_label.encode("utf-8"))
    hasher.update(str(df.shape).encode("utf-8"))
    hasher.update("|".join(map(str, df.columns)).encode("utf-8"))
    row_hashes = pd.util.hash_pandas_object(df, index=True).to_numpy()
    hasher.update(row_hashes.tobytes())
    return hasher.hexdigest()


def summarize_training_data(df: pd.DataFrame) -> DatasetSummary:
    """학습 데이터의 정상·고장 건수, 제품유형 분포, 수치 요약을 계산한다."""
    total_rows = len(df)
    counts = df[TARGET_COLUMN].value_counts().to_dict()
    normal_count = int(counts.get(0, 0))
    failure_count = int(counts.get(1, 0))
    failure_rate = failure_count / total_rows if total_rows > 0 else 0.0

    ptype_counts_raw = df[CATEGORICAL_COLUMN].value_counts().to_dict()
    product_type_counts = {
        ptype: int(ptype_counts_raw.get(ptype, 0)) for ptype in VALID_PRODUCT_TYPES
    }

    stats_df = df[list(NUMERIC_COLUMNS)].agg(["min", "mean", "median", "max", "std"]).T
    stats_df.columns = ["최솟값", "평균", "중앙값", "최댓값", "표준편차"]
    stats_df = stats_df.round(2)

    return DatasetSummary(
        total_rows=total_rows,
        normal_count=normal_count,
        failure_count=failure_count,
        failure_rate=failure_rate,
        product_type_counts=product_type_counts,
        numeric_stats=stats_df,
    )


def build_preprocessor() -> ColumnTransformer:
    """제품유형(L/M/H) OneHotEncoder + 수치형 통과 전처리기를 생성한다."""
    encoder = OneHotEncoder(
        categories=[list(VALID_PRODUCT_TYPES)],
        sparse_output=False,
        handle_unknown="ignore",
    )
    return ColumnTransformer(
        transformers=[
            ("product_type_ohe", encoder, [CATEGORICAL_COLUMN]),
        ],
        remainder="passthrough",
        verbose_feature_names_out=False,
    )


def _create_classifiers() -> dict[str, Any]:
    return {
        MODEL_KEY_DECISION_TREE: DecisionTreeClassifier(
            max_depth=4,
            min_samples_leaf=20,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        MODEL_KEY_HIST_GB: HistGradientBoostingClassifier(
            max_depth=6,
            min_samples_leaf=20,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
    }


def _evaluate_single_model(
    model_key: str,
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    encoded_feature_names: list[str],
) -> ModelEvaluation:
    probs = pipeline.predict_proba(X_test)[:, 1]
    preds = (probs >= POSITIVE_THRESHOLD).astype(int)

    cm = confusion_matrix(y_test, preds, labels=[0, 1])
    tn, fp, fn, tp = (int(v) for v in cm.ravel())

    baseline_preds = np.zeros(len(y_test), dtype=int)
    eval_normal_count = int((y_test == 0).sum())
    eval_failure_count = int((y_test == 1).sum())

    clf = pipeline.named_steps["classifier"]
    if hasattr(clf, "feature_importances_"):
        importances = clf.feature_importances_
    else:
        perm = permutation_importance(
            pipeline,
            X_test,
            y_test,
            scoring="f1",
            n_repeats=5,
            random_state=RANDOM_STATE,
        )
        # HistGradientBoosting의 경우 원본 6개 열 기준 중요도가 반환되므로 열 이름 맞춤
        importance_names = list(FEATURE_COLUMNS)
        imp_df = (
            pd.DataFrame({"변수명": importance_names, "중요도": perm.importances_mean})
            .sort_values("중요도", ascending=False)
            .reset_index(drop=True)
        )
        imp_df["중요도"] = imp_df["중요도"].round(4)
        return ModelEvaluation(
            model_key=model_key,
            model_name=MODEL_DISPLAY_NAMES[model_key],
            accuracy=float(accuracy_score(y_test, preds)),
            recall_failure=float(recall_score(y_test, preds, pos_label=1, zero_division=0)),
            precision_failure=float(precision_score(y_test, preds, pos_label=1, zero_division=0)),
            f1_failure=float(f1_score(y_test, preds, pos_label=1, zero_division=0)),
            tn=tn,
            fp=fp,
            fn=fn,
            tp=tp,
            eval_total=len(y_test),
            eval_normal_count=eval_normal_count,
            eval_failure_count=eval_failure_count,
            baseline_accuracy=float(accuracy_score(y_test, baseline_preds)),
            baseline_recall_failure=0.0,
            baseline_precision_failure=0.0,
            baseline_f1_failure=0.0,
            baseline_fn=eval_failure_count,
            feature_importances=imp_df,
        )

    imp_df = (
        pd.DataFrame({"변수명": encoded_feature_names, "중요도": importances})
        .sort_values("중요도", ascending=False)
        .reset_index(drop=True)
    )
    imp_df["중요도"] = imp_df["중요도"].round(4)

    return ModelEvaluation(
        model_key=model_key,
        model_name=MODEL_DISPLAY_NAMES[model_key],
        accuracy=float(accuracy_score(y_test, preds)),
        recall_failure=float(recall_score(y_test, preds, pos_label=1, zero_division=0)),
        precision_failure=float(precision_score(y_test, preds, pos_label=1, zero_division=0)),
        f1_failure=float(f1_score(y_test, preds, pos_label=1, zero_division=0)),
        tn=tn,
        fp=fp,
        fn=fn,
        tp=tp,
        eval_total=len(y_test),
        eval_normal_count=eval_normal_count,
        eval_failure_count=eval_failure_count,
        baseline_accuracy=float(accuracy_score(y_test, baseline_preds)),
        baseline_recall_failure=0.0,
        baseline_precision_failure=0.0,
        baseline_f1_failure=0.0,
        baseline_fn=eval_failure_count,
        feature_importances=imp_df,
    )


def train_and_evaluate(df: pd.DataFrame, data_signature: str) -> TrainingBundle:
    """80/20 층화 분할 후 학습 데이터에만 전처리를 fit하여 모델을 학습·평가한다."""
    X = df[list(FEATURE_COLUMNS)].copy()
    y = df[TARGET_COLUMN].astype(int).copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    # 학습 범위를 벗어난 입력 감지를 위해 오직 학습(80%) 데이터의 최솟값·최댓값만 기록
    feature_bounds = {
        col: (float(X_train[col].min()), float(X_train[col].max()))
        for col in NUMERIC_COLUMNS
    }

    pipelines: dict[str, Pipeline] = {}
    evaluations: dict[str, ModelEvaluation] = {}
    encoded_feature_names: list[str] = []
    tree_rules_text = ""

    for model_key, clf in _create_classifiers().items():
        preprocessor = build_preprocessor()
        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("classifier", clf),
            ]
        )
        # 전처리 포함 전체 파이프라인을 학습 데이터(X_train, y_train)에만 fit
        pipeline.fit(X_train, y_train)
        pipelines[model_key] = pipeline

        if not encoded_feature_names:
            encoded_feature_names = list(
                pipeline.named_steps["preprocessor"].get_feature_names_out()
            )

        if model_key == MODEL_KEY_DECISION_TREE:
            tree_rules_text = export_text(
                pipeline.named_steps["classifier"],
                feature_names=encoded_feature_names,
                decimals=2,
            )

        evaluations[model_key] = _evaluate_single_model(
            model_key=model_key,
            pipeline=pipeline,
            X_test=X_test,
            y_test=y_test,
            encoded_feature_names=encoded_feature_names,
        )

    return TrainingBundle(
        data_signature=data_signature,
        train_size=len(X_train),
        test_size=len(X_test),
        train_normal_count=int((y_train == 0).sum()),
        train_failure_count=int((y_train == 1).sum()),
        test_normal_count=int((y_test == 0).sum()),
        test_failure_count=int((y_test == 1).sum()),
        feature_bounds=feature_bounds,
        pipelines=pipelines,
        evaluations=evaluations,
        tree_rules_text=tree_rules_text,
        encoded_feature_names=encoded_feature_names,
    )


def predict_with_bundle(
    bundle: TrainingBundle | None,
    df: pd.DataFrame,
    model_key: str = MODEL_KEY_DECISION_TREE,
) -> pd.DataFrame:
    """학습된 모델로 새 데이터의 고장 점수(predict_proba)와 분류 결과를 예측한다.

    정답(고장여부)이 있더라도 예측 입력 및 정확도 계산에 사용하지 않는다.
    """
    if bundle is None:
        raise RuntimeError("모델 학습이 완료되지 않았습니다. 먼저 '모델 학습하기'를 실행하세요.")
    if model_key not in bundle.pipelines:
        raise ValueError(f"알 수 없는 모델 키입니다: {model_key}")

    pipeline = bundle.pipelines[model_key]
    X_pred = df[list(FEATURE_COLUMNS)].copy()

    probs = pipeline.predict_proba(X_pred)[:, 1]
    labels = np.where(probs >= POSITIVE_THRESHOLD, LABEL_FAILURE, LABEL_NORMAL)

    bounds_df = check_out_of_range(X_pred, bundle.feature_bounds)

    result = pd.DataFrame(index=df.index)
    if ID_COLUMN in df.columns:
        result[ID_COLUMN] = df[ID_COLUMN]

    for col in FEATURE_COLUMNS:
        result[col] = X_pred[col]

    result["분류_결과"] = labels
    result["모델_점수"] = np.round(probs, 4)
    result["적용_모델"] = MODEL_DISPLAY_NAMES[model_key]
    result["학습범위_이탈여부"] = bounds_df["학습범위_이탈여부"]
    result["학습범위_이탈_상세"] = bounds_df["학습범위_이탈_상세"]

    return result
