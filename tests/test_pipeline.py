"""설비 고장 분류 파이프라인 및 입력 검증 테스트."""

from __future__ import annotations

import pandas as pd
import pytest

from src.constants import (
    DEFAULT_ERROR_PATH,
    DEFAULT_PRED_PATH,
    DEFAULT_TRAIN_PATH,
    FEATURE_COLUMNS,
    LABEL_FAILURE,
    LABEL_NORMAL,
    MODEL_KEY_DECISION_TREE,
    MODEL_KEY_HIST_GB,
)
from src.ml_pipeline import (
    compute_dataframe_signature,
    predict_with_bundle,
    summarize_training_data,
    train_and_evaluate,
)
from src.validation import (
    read_csv_path,
    validate_dataset,
    validate_single_input,
)


def test_real_training_and_prediction_end_to_end() -> None:
    raw_train = read_csv_path(DEFAULT_TRAIN_PATH)
    train_val = validate_dataset(raw_train, require_target=True)
    assert train_val.is_valid
    assert train_val.cleaned_df is not None
    assert len(train_val.cleaned_df) == 8000

    summary = summarize_training_data(train_val.cleaned_df)
    assert summary.normal_count == 7729
    assert summary.failure_count == 271

    sig = compute_dataframe_signature(train_val.cleaned_df, "default_train")
    bundle = train_and_evaluate(train_val.cleaned_df, data_signature=sig)

    assert bundle.train_size == 6400
    assert bundle.test_size == 1600
    # 전처리 포함 인코딩 열 검증 (L/M/H 3개 + 수치 5개 = 8개)
    assert len(bundle.encoded_feature_names) == 8

    dt_eval = bundle.evaluations[MODEL_KEY_DECISION_TREE]
    hgb_eval = bundle.evaluations[MODEL_KEY_HIST_GB]
    assert dt_eval.tn + dt_eval.fp + dt_eval.fn + dt_eval.tp == 1600
    assert hgb_eval.tn + hgb_eval.fp + hgb_eval.fn + hgb_eval.tp == 1600
    # 추천 모델은 오경보를 줄여 F1이 더 높아야 함
    assert hgb_eval.f1_failure > dt_eval.f1_failure

    # 새 데이터 일괄 예측
    raw_pred = read_csv_path(DEFAULT_PRED_PATH)
    pred_val = validate_dataset(raw_pred, require_target=False)
    assert pred_val.is_valid
    assert pred_val.cleaned_df is not None
    assert len(pred_val.cleaned_df) == 200

    dt_preds = predict_with_bundle(bundle, pred_val.cleaned_df, MODEL_KEY_DECISION_TREE)
    assert len(dt_preds) == 200
    assert set(dt_preds["분류_결과"]).issubset({LABEL_NORMAL, LABEL_FAILURE})
    assert ((dt_preds["모델_점수"] >= 0.5) == (dt_preds["분류_결과"] == LABEL_FAILURE)).all()


def test_predict_blocked_before_training() -> None:
    single_val = validate_single_input(
        {
            "제품유형": "M",
            "대기온도_K": 300.0,
            "공정온도_K": 310.0,
            "회전속도_rpm": 1500,
            "토크_Nm": 40.0,
            "공구사용시간_min": 100,
        }
    )
    assert single_val.is_valid
    with pytest.raises(RuntimeError):
        predict_with_bundle(None, single_val.cleaned_df, MODEL_KEY_DECISION_TREE)


def test_error_csv_detection() -> None:
    raw_err = read_csv_path(DEFAULT_ERROR_PATH)
    err_val = validate_dataset(raw_err, require_target=False)
    assert not err_val.is_valid
    assert len(err_val.issues) == 1
    issue = err_val.issues[0]
    assert issue.row_number == 1
    assert issue.column == "토크_Nm"
    assert issue.value == "숫자오류"
    assert issue.issue_type == "잘못된 숫자"


def test_missing_columns_empty_and_invalid_product_type() -> None:
    missing_df = pd.DataFrame([{"제품유형": "L", "대기온도_K": "300"}])
    res_missing = validate_dataset(missing_df, require_target=False)
    assert not res_missing.is_valid
    assert res_missing.issues[0].issue_type == "필수 열 누락"

    bad_rows_df = pd.DataFrame(
        [
            {
                "제품유형": "X",
                "대기온도_K": "",
                "공정온도_K": "310.0",
                "회전속도_rpm": "1500",
                "토크_Nm": "40.0",
                "공구사용시간_min": "50",
            }
        ]
    )
    res_bad = validate_dataset(bad_rows_df, require_target=False)
    assert not res_bad.is_valid
    issue_types = {i.issue_type for i in res_bad.issues}
    assert "제품유형 오류" in issue_types
    assert "빈값 오류" in issue_types


def test_out_of_range_detection_and_target_ignored_in_prediction() -> None:
    raw_train = read_csv_path(DEFAULT_TRAIN_PATH)
    train_df = validate_dataset(raw_train, require_target=True).cleaned_df
    assert train_df is not None
    bundle = train_and_evaluate(train_df, "sig")

    # 학습 범위를 벗어난 입력 + 정답 열(고장여부)이 섞여 들어온 경우에도 무시·감지 확인
    extreme_df = pd.DataFrame(
        [
            {
                "제품유형": "H",
                "대기온도_K": 350.0,
                "공정온도_K": 310.0,
                "회전속도_rpm": 1500.0,
                "토크_Nm": 120.0,
                "공구사용시간_min": 50.0,
                "고장여부": 1,
            }
        ]
    )
    preds = predict_with_bundle(bundle, extreme_df[list(FEATURE_COLUMNS)], MODEL_KEY_HIST_GB)
    assert bool(preds.iloc[0]["학습범위_이탈여부"]) is True
    assert "대기온도_K" in preds.iloc[0]["학습범위_이탈_상세"]
    assert "토크_Nm" in preds.iloc[0]["학습범위_이탈_상세"]
