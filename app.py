"""설비 고장 분류 Streamlit 웹 애플리케이션 (UI 전담 모듈)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.constants import (
    CATEGORICAL_COLUMN,
    DEFAULT_ERROR_PATH,
    DEFAULT_PRED_PATH,
    DEFAULT_TRAIN_PATH,
    LABEL_FAILURE,
    LABEL_NORMAL,
    MODEL_DISPLAY_NAMES,
    MODEL_KEY_DECISION_TREE,
    MODEL_KEY_HIST_GB,
    NUMERIC_SPECS,
    POSITIVE_THRESHOLD,
    VALID_PRODUCT_TYPES,
)
from src.manuals import COMMON_FORMULAS, SCREEN_MANUALS
from src.ml_pipeline import (
    TrainingBundle,
    compute_dataframe_signature,
    predict_with_bundle,
    summarize_training_data,
    train_and_evaluate,
)
from src.validation import (
    read_csv_bytes,
    read_csv_path,
    validate_dataset,
    validate_single_input,
)

st.set_page_config(
    page_title="설비 고장 분류 앱",
    page_icon="⚙️",
    layout="wide",
)

SCREEN_OPTIONS = {
    "train": "1. 학습 데이터 & 모델 학습",
    "eval": "2. 평가 결과 & 모델 비교",
    "single": "3. 단건 직접 입력 예측",
    "batch": "4. 새 CSV 일괄 예측 & 오류 확인",
}


def _init_session_state() -> None:
    defaults = {
        "active_screen": "train",
        "training_data_signature": None,
        "training_bundle": None,
        "training_reset_notice": None,
        "uploaded_train_bytes": None,
        "uploaded_train_name": None,
        "train_upload_mode": "업로드 파일만 사용",
        "train_uploader_nonce": 0,
        "single_inputs_saved": {
            CATEGORICAL_COLUMN: "M",
            **{spec.column: float(spec.default_value) for spec in NUMERIC_SPECS},
        },
        "single_prediction_result": None,
        "batch_input_signature": None,
        "batch_prediction_result": None,
        "batch_reset_notice": None,
        "uploaded_batch_bytes": None,
        "uploaded_batch_name": None,
        "batch_uploader_nonce": 0,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _reset_model_and_predictions(reason: str | None = None) -> None:
    had_state = (
        st.session_state.get("training_bundle") is not None
        or st.session_state.get("single_prediction_result") is not None
        or st.session_state.get("batch_prediction_result") is not None
    )
    st.session_state["training_bundle"] = None
    st.session_state["single_prediction_result"] = None
    st.session_state["batch_prediction_result"] = None
    if had_state and reason:
        st.session_state["training_reset_notice"] = reason


def _render_top_bar_with_manual(screen_key: str) -> None:
    """상단 제목과 우측 상단 화면별 사용 매뉴얼·수식 팝오버를 렌더링한다."""
    manual = SCREEN_MANUALS[screen_key]
    col_title, col_manual = st.columns([0.72, 0.28], vertical_alignment="center")

    with col_title:
        st.title("⚙️ 설비 고장 분류 앱")
        st.caption(
            "로컬 scikit-learn 기반 설비 고장 분류기 · 외부 AI API 미사용 · "
            "잔여 수명 예측 및 설비 자동 조치 기능 없음"
        )

    with col_manual:
        with st.popover("📖 매뉴얼 · 수식", use_container_width=True):
            tab_guide, tab_formula = st.tabs(["현재 화면 매뉴얼", "전체 수식 정리"])

            with tab_guide:
                st.subheader(manual.screen_title)
                st.markdown("**사용 순서**")
                for idx, step in enumerate(manual.steps, start=1):
                    st.markdown(f"{idx}. {step}")

                st.markdown("**주의 및 제한 사항**")
                for item in manual.cautions:
                    st.markdown(f"- {item}")

                st.divider()
                st.markdown("**이 화면의 핵심 수식**")
                for f_item in manual.formulas:
                    st.markdown(f"**{f_item.title}**")
                    st.latex(f_item.latex)
                    st.caption(f_item.explanation)

            with tab_formula:
                st.subheader("앱 전체 수학·평가 수식 정리")
                for f_item in COMMON_FORMULAS:
                    st.markdown(f"**{f_item.title}**")
                    st.latex(f_item.latex)
                    st.caption(f_item.explanation)


def _render_sidebar_status() -> None:
    bundle: TrainingBundle | None = st.session_state.get("training_bundle")
    with st.sidebar:
        st.header("현재 상태")
        if bundle is None:
            st.warning("모델 상태: **미학습**\n\n먼저 '1. 학습 데이터 & 모델 학습'에서 모델을 학습하세요.")
        else:
            st.success(
                f"모델 상태: **학습 완료**\n\n"
                f"- 학습 건수: {bundle.train_size:,}건 (고장 {bundle.train_failure_count:,}건)\n"
                f"- 평가 건수: {bundle.test_size:,}건 (고장 {bundle.test_failure_count:,}건)"
            )
            dt_eval = bundle.evaluations[MODEL_KEY_DECISION_TREE]
            hgb_eval = bundle.evaluations[MODEL_KEY_HIST_GB]
            st.markdown(
                f"**평가 요약 (별도 20%)**\n"
                f"- 의사결정나무 F1: `{dt_eval.f1_failure:.3f}` / 재현율 `{dt_eval.recall_failure:.1%}`\n"
                f"- 추천 모델 F1: `{hgb_eval.f1_failure:.3f}` / 재현율 `{hgb_eval.recall_failure:.1%}`"
            )

        st.divider()
        st.markdown(
            "**입력 변수 (6개 고정)**\n"
            "- `제품유형` (L / M / H)\n"
            "- `대기온도_K`, `공정온도_K`\n"
            "- `회전속도_rpm`, `토크_Nm`\n"
            "- `공구사용시간_min`\n\n"
            "*`사례ID`와 `고장여부`는 입력에서 제외됩니다.*"
        )


def _build_template_csv(include_target: bool) -> bytes:
    sample = {
        "사례ID": ["NEW-001", "NEW-002"],
        "제품유형": ["M", "L"],
        "대기온도_K": [300.1, 302.5],
        "공정온도_K": [310.2, 311.8],
        "회전속도_rpm": [1520, 1410],
        "토크_Nm": [41.5, 58.2],
        "공구사용시간_min": [85, 190],
    }
    if include_target:
        sample["고장여부"] = [0, 1]
    return pd.DataFrame(sample).to_csv(index=False).encode("utf-8-sig")


def _load_training_source() -> tuple[pd.DataFrame | None, str | None]:
    with st.container(border=True):
        up_col, tpl_col = st.columns([0.76, 0.24], vertical_alignment="center")
        with up_col:
            uploaded = st.file_uploader(
                "📤 신규 학습용 CSV 파일 업로드 (업로드하지 않으면 기본 데이터 `data/설비_학습용.csv` 사용)",
                type=["csv"],
                key=f"train_csv_uploader_{st.session_state['train_uploader_nonce']}",
                help="필수 열 6개(제품유형, 대기온도_K, 공정온도_K, 회전속도_rpm, 토크_Nm, 공구사용시간_min)와 정답 열(고장여부: 0 또는 1)이 포함되어야 합니다.",
            )
        with tpl_col:
            st.download_button(
                "📄 학습용 양식 CSV",
                data=_build_template_csv(include_target=True),
                file_name="설비_학습용_양식.csv",
                mime="text/csv",
                use_container_width=True,
            )

        if uploaded is not None:
            new_bytes = uploaded.getvalue()
            if st.session_state.get("uploaded_train_bytes") != new_bytes:
                st.session_state["uploaded_train_bytes"] = new_bytes
                st.session_state["uploaded_train_name"] = uploaded.name

        has_uploaded = st.session_state.get("uploaded_train_bytes") is not None
        if has_uploaded:
            info_col, mode_col, clear_col = st.columns([0.36, 0.44, 0.20], vertical_alignment="center")
            with info_col:
                st.success(f"업로드 파일 적용 중: **{st.session_state['uploaded_train_name']}**")
            with mode_col:
                st.radio(
                    "적용 방식",
                    options=("업로드 파일만 사용", "기본 데이터 + 업로드 파일 합쳐서 사용"),
                    horizontal=True,
                    key="train_upload_mode",
                )
            with clear_col:
                if st.button("기본 파일로 되돌리기", use_container_width=True):
                    st.session_state["uploaded_train_bytes"] = None
                    st.session_state["uploaded_train_name"] = None
                    st.session_state["train_uploader_nonce"] += 1
                    st.rerun()

    raw_df: pd.DataFrame | None = None
    source_label = ""

    if not st.session_state.get("uploaded_train_bytes"):
        st.caption("현재 학습 데이터: **기본 데이터 (`data/설비_학습용.csv`)**")
        try:
            raw_df = read_csv_path(DEFAULT_TRAIN_PATH)
            source_label = f"default:{DEFAULT_TRAIN_PATH}"
        except Exception as exc:
            st.error(f"기본 학습 파일을 읽는 중 오류가 발생했습니다: {exc}")
            return None, None
    else:
        raw_bytes = st.session_state["uploaded_train_bytes"]
        upload_name = st.session_state.get("uploaded_train_name") or "uploaded.csv"
        file_hash = hashlib.sha256(raw_bytes).hexdigest()[:12]
        mode = st.session_state.get("train_upload_mode", "업로드 파일만 사용")
        try:
            uploaded_df = read_csv_bytes(raw_bytes)
        except Exception as exc:
            st.error(f"업로드한 학습 파일을 읽을 수 없습니다: {exc}")
            st.session_state["training_data_signature"] = None
            _reset_model_and_predictions("학습 파일 읽기 오류로 기존 모델과 예측 결과를 초기화했습니다.")
            return None, None

        if mode == "업로드 파일만 사용":
            raw_df = uploaded_df
            source_label = f"upload_only:{upload_name}:{file_hash}"
        else:
            upload_check = validate_dataset(uploaded_df, require_target=True)
            if not upload_check.is_valid:
                st.error("업로드한 신규 학습 파일 검증에 실패해 기존 데이터와 병합할 수 없습니다.")
                st.dataframe(upload_check.to_dataframe(), use_container_width=True, hide_index=True)
                st.session_state["training_data_signature"] = None
                _reset_model_and_predictions("유효하지 않은 학습 파일이 업로드되어 기존 모델과 예측 결과를 초기화했습니다.")
                return None, None
            base_df = read_csv_path(DEFAULT_TRAIN_PATH)
            raw_df = pd.concat([base_df, uploaded_df], ignore_index=True)
            source_label = f"merged:{DEFAULT_TRAIN_PATH}+{upload_name}:{file_hash}"

    validation = validate_dataset(raw_df, require_target=True)
    if not validation.is_valid or validation.cleaned_df is None:
        st.error("학습 데이터 검증에 실패했습니다. 아래 오류를 수정한 뒤 다시 시도하세요.")
        st.dataframe(validation.to_dataframe(), use_container_width=True, hide_index=True)
        st.session_state["training_data_signature"] = None
        _reset_model_and_predictions("유효하지 않은 학습 데이터가 선택되어 기존 모델과 예측 결과를 초기화했습니다.")
        return None, None

    cleaned_df = validation.cleaned_df
    new_sig = compute_dataframe_signature(cleaned_df, source_label=source_label)
    prev_sig = st.session_state.get("training_data_signature")

    if prev_sig is not None and prev_sig != new_sig:
        _reset_model_and_predictions("학습 자료가 변경되어 이전 학습 모델과 예측 결과를 초기화했습니다.")
    st.session_state["training_data_signature"] = new_sig

    return cleaned_df, source_label


def _render_train_screen() -> None:
    st.header("1. 학습 데이터 확인 및 모델 학습")

    if st.session_state.get("training_reset_notice"):
        st.info(st.session_state.pop("training_reset_notice"))

    train_df, _ = _load_training_source()
    if train_df is None:
        return

    summary = summarize_training_data(train_df)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("전체 학습 데이터", f"{summary.total_rows:,}건")
    c2.metric("정상 (0)", f"{summary.normal_count:,}건")
    c3.metric("고장 (1)", f"{summary.failure_count:,}건")
    c4.metric("고장 비율", f"{summary.failure_rate:.2%}")

    col_left, col_right = st.columns([0.62, 0.38])
    with col_left:
        st.subheader("학습 데이터 미리보기 (상위 100행)")
        st.dataframe(train_df.head(100), use_container_width=True, height=300)

    with col_right:
        st.subheader("정상 · 고장 및 제품유형 분포")
        fig_target = px.bar(
            x=["정상 (0)", "고장 (1)"],
            y=[summary.normal_count, summary.failure_count],
            color=["정상 (0)", "고장 (1)"],
            color_discrete_map={"정상 (0)": "#2E86AB", "고장 (1)": "#D9534F"},
            text=[f"{summary.normal_count:,}건", f"{summary.failure_count:,}건"],
            labels={"x": "고장여부", "y": "건수"},
            title="정상 · 고장 건수",
        )
        fig_target.update_layout(showlegend=False, height=295, margin=dict(t=40, b=20, l=20, r=20))
        st.plotly_chart(fig_target, use_container_width=True)

    with st.expander("수치형 입력 변수 범위 및 제품유형 건수 보기", expanded=False):
        p_cols = st.columns(len(VALID_PRODUCT_TYPES))
        for idx, ptype in enumerate(VALID_PRODUCT_TYPES):
            p_cols[idx].metric(f"제품유형 {ptype}", f"{summary.product_type_counts[ptype]:,}건")
        st.dataframe(summary.numeric_stats, use_container_width=True)

    st.divider()
    st.subheader("모델 학습 실행")
    st.markdown(
        "- **데이터 분할**: 학습 80% / 별도 평가 20% (정상·고장 비율 유지 `stratify`, `random_state=42`)\n"
        "- **전처리**: `제품유형`(L/M/H) `OneHotEncoder`는 **80% 학습 자료에만 `fit`**합니다.\n"
        "- **학습 모델**: `DecisionTreeClassifier(max_depth=4, min_samples_leaf=20, class_weight='balanced', random_state=42)` + "
        "추천 모델 `HistGradientBoostingClassifier(max_depth=6, min_samples_leaf=20, class_weight='balanced', random_state=42)`"
    )

    if st.button("🚀 모델 학습하기", type="primary"):
        with st.spinner("80% 학습 데이터로 전처리 및 두 모델을 학습하고 20% 평가 자료로 검증 중입니다..."):
            bundle = train_and_evaluate(
                train_df,
                data_signature=st.session_state["training_data_signature"],
            )
            st.session_state["training_bundle"] = bundle
            st.session_state["single_prediction_result"] = None
            st.session_state["batch_prediction_result"] = None
        st.success(
            f"모델 학습이 완료되었습니다! (학습 {bundle.train_size:,}건 / 별도 평가 {bundle.test_size:,}건). "
            "상단의 '2. 평가 결과 & 모델 비교' 또는 예측 화면으로 이동하세요."
        )

    bundle: TrainingBundle | None = st.session_state.get("training_bundle")
    if bundle is not None:
        st.info(
            f"현재 학습된 모델 요약 — 학습 {bundle.train_size:,}건(정상 {bundle.train_normal_count:,}, 고장 {bundle.train_failure_count:,}) | "
            f"평가 {bundle.test_size:,}건(정상 {bundle.test_normal_count:,}, 고장 {bundle.test_failure_count:,})"
        )
        with st.expander("학습된 의사결정나무(DecisionTree) 분기 규칙 보기"):
            st.code(bundle.tree_rules_text, language="text")


def _plot_confusion_matrix(tn: int, fp: int, fn: int, tp: int, title: str) -> go.Figure:
    z = [[tn, fp], [fn, tp]]
    text = [
        [f"정상→정상 (TN)<br><b>{tn:,}건</b>", f"정상→고장 오경보 (FP)<br><b>{fp:,}건</b>"],
        [f"고장→정상 놓침 (FN)<br><b>{fn:,}건</b>", f"고장→고장 적중 (TP)<br><b>{tp:,}건</b>"],
    ]
    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=["예측: 정상 (0)", "예측: 고장 (1)"],
            y=["실제: 정상 (0)", "실제: 고장 (1)"],
            text=text,
            texttemplate="%{text}",
            colorscale="Blues",
            showscale=False,
        )
    )
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(title=title, height=320, margin=dict(t=45, b=25, l=20, r=20))
    return fig


def _render_eval_screen() -> None:
    st.header("2. 별도 평가 결과 및 모델 비교 (평가 20%)")
    bundle: TrainingBundle | None = st.session_state.get("training_bundle")
    if bundle is None:
        st.warning("아직 학습된 모델이 없습니다. '1. 학습 데이터 & 모델 학습' 화면에서 먼저 '모델 학습하기'를 눌러주세요.")
        return

    dt_eval = bundle.evaluations[MODEL_KEY_DECISION_TREE]
    hgb_eval = bundle.evaluations[MODEL_KEY_HIST_GB]

    st.caption(
        f"평가 데이터 총 {dt_eval.eval_total:,}건 (실제 정상 {dt_eval.eval_normal_count:,}건, "
        f"실제 고장 {dt_eval.eval_failure_count:,}건) 기준"
    )

    comp_rows = [
        {
            "모델": "기준 모델 (전부 정상으로 예측)",
            "정확도": dt_eval.baseline_accuracy,
            "고장 재현율 (Recall)": dt_eval.baseline_recall_failure,
            "정밀도 (Precision)": dt_eval.baseline_precision_failure,
            "F1 점수": dt_eval.baseline_f1_failure,
            "놓친 고장 (FN)": dt_eval.baseline_fn,
            "오경보 (FP)": 0,
        },
        {
            "모델": dt_eval.model_name,
            "정확도": dt_eval.accuracy,
            "고장 재현율 (Recall)": dt_eval.recall_failure,
            "정밀도 (Precision)": dt_eval.precision_failure,
            "F1 점수": dt_eval.f1_failure,
            "놓친 고장 (FN)": dt_eval.fn,
            "오경보 (FP)": dt_eval.fp,
        },
        {
            "모델": hgb_eval.model_name,
            "정확도": hgb_eval.accuracy,
            "고장 재현율 (Recall)": hgb_eval.recall_failure,
            "정밀도 (Precision)": hgb_eval.precision_failure,
            "F1 점수": hgb_eval.f1_failure,
            "놓친 고장 (FN)": hgb_eval.fn,
            "오경보 (FP)": hgb_eval.fp,
        },
    ]
    comp_df = pd.DataFrame(comp_rows)
    st.subheader("모델 vs 전부 정상 기준 비교표")
    st.dataframe(
        comp_df.style.format(
            {
                "정확도": "{:.2%}",
                "고장 재현율 (Recall)": "{:.2%}",
                "정밀도 (Precision)": "{:.2%}",
                "F1 점수": "{:.4f}",
                "놓친 고장 (FN)": "{:,d}건",
                "오경보 (FP)": "{:,d}건",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

    st.info(
        f"**전부 정상 예측 기준과의 비교 해설**\n"
        f"- 전부 정상(0)으로만 예측하면 정확도는 **{dt_eval.baseline_accuracy:.2%}**로 높아 보이지만, "
        f"실제 고장 **{dt_eval.baseline_fn}건을 전부 놓쳐 고장 재현율과 F1이 0%**입니다.\n"
        f"- **의사결정나무**는 실제 고장 {dt_eval.eval_failure_count}건 중 **{dt_eval.tp}건을 탐지**(재현율 {dt_eval.recall_failure:.1%})하고 "
        f"놓친 고장(FN)은 **{dt_eval.fn}건**이지만, 오경보(FP)가 **{dt_eval.fp}건** 발생합니다.\n"
        f"- **추천 모델(히스토그램 그래디언트 부스팅)**은 오경보(FP)를 **{hgb_eval.fp}건**으로 크게 줄여 "
        f"정밀도 **{hgb_eval.precision_failure:.1%}**, F1 **{hgb_eval.f1_failure:.4f}**를 달성합니다 "
        f"(놓친 고장 FN **{hgb_eval.fn}건**, 적중 TP **{hgb_eval.tp}건**)."
    )

    # 비교 막대 그래프
    metric_melt = comp_df.melt(
        id_vars="모델",
        value_vars=["정확도", "고장 재현율 (Recall)", "정밀도 (Precision)", "F1 점수"],
        var_name="지표",
        value_name="점수",
    )
    fig_comp = px.bar(
        metric_melt,
        x="지표",
        y="점수",
        color="모델",
        barmode="group",
        text_auto=".2f",
        title="평가 지표 비교 (별도 평가 데이터 20%)",
    )
    fig_comp.update_layout(yaxis_range=[0, 1.08], height=360)
    st.plotly_chart(fig_comp, use_container_width=True)

    st.subheader("혼동표 (Confusion Matrix) 및 놓친 고장 · 오경보")
    cm_col1, cm_col2 = st.columns(2)
    with cm_col1:
        st.plotly_chart(
            _plot_confusion_matrix(
                dt_eval.tn, dt_eval.fp, dt_eval.fn, dt_eval.tp, "의사결정나무 혼동표"
            ),
            use_container_width=True,
        )
        st.markdown(
            f"- **놓친 고장 (FN)**: `{dt_eval.fn}건` (실제 고장인데 정상으로 예측)\n"
            f"- **오경보 (FP)**: `{dt_eval.fp}건` (실제 정상인데 고장으로 예측)"
        )
    with cm_col2:
        st.plotly_chart(
            _plot_confusion_matrix(
                hgb_eval.tn, hgb_eval.fp, hgb_eval.fn, hgb_eval.tp, "추천 모델 (HistGB) 혼동표"
            ),
            use_container_width=True,
        )
        st.markdown(
            f"- **놓친 고장 (FN)**: `{hgb_eval.fn}건` (실제 고장인데 정상으로 예측)\n"
            f"- **오경보 (FP)**: `{hgb_eval.fp}건` (실제 정상인데 고장으로 예측)"
        )

    st.subheader("주요 영향 변수 (Feature Importance)")
    imp_col1, imp_col2 = st.columns(2)
    with imp_col1:
        fig_imp_dt = px.bar(
            dt_eval.feature_importances,
            x="중요도",
            y="변수명",
            orientation="h",
            title="의사결정나무 변수 중요도 (지니 불순도 감소 기준)",
        )
        fig_imp_dt.update_yaxes(autorange="reversed")
        fig_imp_dt.update_layout(height=300)
        st.plotly_chart(fig_imp_dt, use_container_width=True)
    with imp_col2:
        fig_imp_hgb = px.bar(
            hgb_eval.feature_importances,
            x="중요도",
            y="변수명",
            orientation="h",
            title="추천 모델 변수 중요도 (평가 데이터 순열 중요도 F1 기준)",
        )
        fig_imp_hgb.update_yaxes(autorange="reversed")
        fig_imp_hgb.update_layout(height=300)
        st.plotly_chart(fig_imp_hgb, use_container_width=True)


def _render_score_gauge(score: float, label: str) -> go.Figure:
    color = "#D9534F" if score >= POSITIVE_THRESHOLD else "#2E86AB"
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score,
            number={"valueformat": ".4f"},
            title={"text": f"모델 점수 (임계값 {POSITIVE_THRESHOLD})<br>판정: {label}"},
            gauge={
                "axis": {"range": [0, 1]},
                "bar": {"color": color},
                "threshold": {
                    "line": {"color": "black", "width": 3},
                    "thickness": 0.8,
                    "value": POSITIVE_THRESHOLD,
                },
                "steps": [
                    {"range": [0, POSITIVE_THRESHOLD], "color": "#EBF5FB"},
                    {"range": [POSITIVE_THRESHOLD, 1], "color": "#FDEDEC"},
                ],
            },
        )
    )
    fig.update_layout(height=280, margin=dict(t=60, b=20, l=20, r=20))
    return fig


def _render_single_screen() -> None:
    st.header("3. 단건 조건 직접 입력 예측")
    bundle: TrainingBundle | None = st.session_state.get("training_bundle")
    is_trained = bundle is not None

    if not is_trained:
        st.warning(
            "모델 학습 전에는 예측을 실행할 수 없습니다. "
            "먼저 '1. 학습 데이터 & 모델 학습' 화면에서 '모델 학습하기'를 실행하세요."
        )

    selected_model = st.selectbox(
        "예측에 사용할 모델 선택",
        options=[MODEL_KEY_DECISION_TREE, MODEL_KEY_HIST_GB],
        format_func=lambda k: MODEL_DISPLAY_NAMES[k],
        key="single_model_key",
    )

    saved_inputs: dict[str, object] = st.session_state["single_inputs_saved"]

    with st.container(border=True):
        col_cat, col_hint = st.columns([0.35, 0.65])
        with col_cat:
            ptype_key = "single_widget_product_type"
            if ptype_key not in st.session_state:
                st.session_state[ptype_key] = saved_inputs[CATEGORICAL_COLUMN]
            product_type = st.selectbox(
                "제품유형 (L / M / H)",
                options=list(VALID_PRODUCT_TYPES),
                key=ptype_key,
            )
            saved_inputs[CATEGORICAL_COLUMN] = product_type
        with col_hint:
            st.caption(
                "수치를 바꾼 뒤 Enter를 누르거나 아래 예측 버튼을 누르면 즉시 반영됩니다. "
                "학습 범위를 벗어난 숫자도 입력할 수 있으며, 예측 시 '학습 범위 이탈'로 별도 경고 표시됩니다."
            )

        num_cols = st.columns(5)
        user_inputs: dict[str, object] = {CATEGORICAL_COLUMN: product_type}
        for idx, spec in enumerate(NUMERIC_SPECS):
            with num_cols[idx]:
                bounds_hint = ""
                if bundle is not None and spec.column in bundle.feature_bounds:
                    bmin, bmax = bundle.feature_bounds[spec.column]
                    bounds_hint = f"학습 범위: {bmin:g} ~ {bmax:g}"
                w_key = f"single_widget_{spec.column}"
                if w_key not in st.session_state:
                    st.session_state[w_key] = float(saved_inputs[spec.column])
                val = st.number_input(
                    spec.label,
                    step=float(spec.step),
                    key=w_key,
                    help=f"{spec.help_text} ({bounds_hint})" if bounds_hint else spec.help_text,
                )
                saved_inputs[spec.column] = float(val)
                user_inputs[spec.column] = float(val)
                if bounds_hint:
                    st.caption(bounds_hint)

        btn_col1, btn_col2 = st.columns([0.28, 0.72])
        with btn_col1:
            submitted = st.button(
                "🔍 단건 예측 실행",
                type="primary",
                use_container_width=True,
                disabled=not is_trained,
                key="run_single_predict_btn",
            )
        with btn_col2:
            if st.button("↩️ 입력값 기본값으로 초기화", key="reset_single_inputs_btn"):
                st.session_state["single_inputs_saved"] = {
                    CATEGORICAL_COLUMN: "M",
                    **{spec.column: float(spec.default_value) for spec in NUMERIC_SPECS},
                }
                st.session_state["single_widget_product_type"] = "M"
                for spec in NUMERIC_SPECS:
                    st.session_state[f"single_widget_{spec.column}"] = float(spec.default_value)
                st.session_state["single_prediction_result"] = None
                st.rerun()

    if submitted and bundle is not None:
        val_res = validate_single_input(user_inputs)
        if not val_res.is_valid or val_res.cleaned_df is None:
            st.error("입력값 검증 오류가 발생했습니다.")
            st.dataframe(val_res.to_dataframe(), use_container_width=True, hide_index=True)
            st.session_state["single_prediction_result"] = None
        else:
            pred_df = predict_with_bundle(bundle, val_res.cleaned_df, model_key=selected_model)
            st.session_state["single_prediction_result"] = pred_df

    result_df: pd.DataFrame | None = st.session_state.get("single_prediction_result")
    if result_df is not None and not result_df.empty:
        row = result_df.iloc[0]
        score = float(row["모델_점수"])
        label = str(row["분류_결과"])
        out_of_range = bool(row["학습범위_이탈여부"])
        out_detail = str(row["학습범위_이탈_상세"])

        if label == LABEL_FAILURE:
            st.error(f"분류 결과: **{label}** (고장 클래스 모델 점수: `{score:.4f}` ≥ {POSITIVE_THRESHOLD})")
        else:
            st.success(f"분류 결과: **{label}** (고장 클래스 모델 점수: `{score:.4f}` < {POSITIVE_THRESHOLD})")

        if out_of_range:
            st.warning(f"⚠️ **학습 범위 이탈 입력 감지**: {out_detail} (참고용 예측이며 외삽 주의 필요)")

        st.caption(
            "※ 모델 점수(`predict_proba`)는 모델 내부 분류 점수(0~1)이며, 검증된 실제 고장 확률이 아닙니다. "
            "고장까지 남은 시간을 예측하거나 설비를 자동 조치하지 않습니다."
        )

        g_col, t_col = st.columns([0.42, 0.58])
        with g_col:
            st.plotly_chart(_render_score_gauge(score, label), use_container_width=True)
        with t_col:
            st.subheader("단건 예측 결과 표")
            summary_view = pd.DataFrame(
                {
                    "항목": list(result_df.columns),
                    "값": [str(row[col]) for col in result_df.columns],
                }
            )
            st.dataframe(summary_view, use_container_width=True, hide_index=True, height=340)
            csv_bytes = result_df.to_csv(index=False).encode("utf-8-sig")
            st.download_button(
                label="📥 단건 예측 결과 CSV 다운로드",
                data=csv_bytes,
                file_name="설비_단건예측결과.csv",
                mime="text/csv",
            )


def _render_batch_screen() -> None:
    st.header("4. 새 CSV 일괄 예측 및 오류 확인")
    bundle: TrainingBundle | None = st.session_state.get("training_bundle")
    is_trained = bundle is not None

    if not is_trained:
        st.warning(
            "모델 학습 전에는 예측을 실행할 수 없습니다. "
            "먼저 '1. 학습 데이터 & 모델 학습' 화면에서 '모델 학습하기'를 실행하세요."
        )

    with st.container(border=True):
        up_col, tpl_col = st.columns([0.76, 0.24], vertical_alignment="center")
        with up_col:
            uploaded_pred = st.file_uploader(
                "📤 예측할 새 CSV 파일 업로드 (업로드하지 않으면 아래 선택된 기본 파일 사용)",
                type=["csv"],
                key=f"batch_csv_uploader_{st.session_state['batch_uploader_nonce']}",
                help="필수 입력 6개 열(제품유형, 대기온도_K, 공정온도_K, 회전속도_rpm, 토크_Nm, 공구사용시간_min)이 포함되어야 합니다.",
            )
        with tpl_col:
            st.download_button(
                "📄 예측용 양식 CSV",
                data=_build_template_csv(include_target=False),
                file_name="설비_예측용_양식.csv",
                mime="text/csv",
                use_container_width=True,
            )

        if uploaded_pred is not None:
            new_pred_bytes = uploaded_pred.getvalue()
            if st.session_state.get("uploaded_batch_bytes") != new_pred_bytes:
                st.session_state["uploaded_batch_bytes"] = new_pred_bytes
                st.session_state["uploaded_batch_name"] = uploaded_pred.name

        if st.session_state.get("uploaded_batch_bytes") is not None:
            b_info_col, b_clear_col = st.columns([0.75, 0.25], vertical_alignment="center")
            with b_info_col:
                st.success(f"업로드 예측 파일 적용 중: **{st.session_state['uploaded_batch_name']}**")
            with b_clear_col:
                if st.button("업로드 해제 (기본 파일 사용)", use_container_width=True):
                    st.session_state["uploaded_batch_bytes"] = None
                    st.session_state["uploaded_batch_name"] = None
                    st.session_state["batch_uploader_nonce"] += 1
                    st.rerun()

    pred_source = st.radio(
        "기본 제공 예측 파일 선택 (업로드 파일이 없을 때 적용)",
        options=(
            "새 데이터 예측용 (data/설비_새데이터_예측용.csv)",
            "오류 확인용 테스트 (data/설비_오류확인용.csv)",
        ),
        horizontal=True,
        key="batch_source_choice",
        disabled=st.session_state.get("uploaded_batch_bytes") is not None,
    )

    raw_df: pd.DataFrame | None = None
    file_sig: str | None = None
    file_label = ""

    if st.session_state.get("uploaded_batch_bytes") is not None:
        raw_bytes = st.session_state["uploaded_batch_bytes"]
        upload_name = st.session_state.get("uploaded_batch_name") or "uploaded_pred.csv"
        try:
            raw_df = read_csv_bytes(raw_bytes)
            file_sig = f"upload_pred:{upload_name}:{hashlib.sha256(raw_bytes).hexdigest()}"
            file_label = Path(upload_name).stem
        except Exception as exc:
            st.error(f"업로드한 예측 CSV를 읽을 수 없습니다: {exc}")
            file_sig = f"upload_err:{upload_name}"
            raw_df = None
    elif pred_source.startswith("새 데이터"):
        try:
            raw_bytes = Path(DEFAULT_PRED_PATH).read_bytes()
            raw_df = read_csv_bytes(raw_bytes)
            file_sig = f"default_pred:{hashlib.sha256(raw_bytes).hexdigest()}"
            file_label = "설비_새데이터_예측용"
        except Exception as exc:
            st.error(f"기본 예측 파일을 읽을 수 없습니다: {exc}")
            file_sig = "error_default_pred"
    else:
        try:
            raw_bytes = Path(DEFAULT_ERROR_PATH).read_bytes()
            raw_df = read_csv_bytes(raw_bytes)
            file_sig = f"default_err:{hashlib.sha256(raw_bytes).hexdigest()}"
            file_label = "설비_오류확인용"
        except Exception as exc:
            st.error(f"오류 확인용 파일을 읽을 수 없습니다: {exc}")
            file_sig = "error_default_err"

    # 예측 파일이 바뀌면 이전 일괄 예측 결과 즉시 초기화
    if st.session_state.get("batch_input_signature") != file_sig:
        had_prev = st.session_state.get("batch_prediction_result") is not None
        st.session_state["batch_input_signature"] = file_sig
        st.session_state["batch_prediction_result"] = None
        if had_prev:
            st.info("예측 파일이 변경되어 이전 일괄 예측 결과를 초기화했습니다.")

    if raw_df is None:
        return

    with st.expander("원본 업로드 데이터 미리보기 (상위 20행)", expanded=False):
        st.dataframe(raw_df.head(20), use_container_width=True)

    validation = validate_dataset(raw_df, require_target=False)
    if not validation.is_valid or validation.cleaned_df is None:
        st.error(
            "입력 파일에서 오류가 발견되어 예측을 중단했습니다. "
            f"({', '.join(validation.summary_messages)})"
        )
        st.dataframe(validation.to_dataframe(), use_container_width=True, hide_index=True)
        return

    cleaned_pred_df = validation.cleaned_df
    if "고장여부" in raw_df.columns:
        st.info(
            "업로드한 파일에 `고장여부` 열이 포함되어 있지만, 새 자료 예측 시에는 입력에서 제외되며 "
            "정답 없는 예측 규칙에 따라 정확도를 계산하지 않습니다."
        )

    col_m, col_btn = st.columns([0.65, 0.35], vertical_alignment="bottom")
    with col_m:
        batch_model_key = st.selectbox(
            "일괄 예측에 사용할 모델",
            options=[MODEL_KEY_DECISION_TREE, MODEL_KEY_HIST_GB],
            format_func=lambda k: MODEL_DISPLAY_NAMES[k],
            key="batch_model_key",
        )
    with col_btn:
        run_batch = st.button(
            "📊 일괄 예측 실행",
            type="primary",
            use_container_width=True,
            disabled=not is_trained,
        )

    if run_batch and bundle is not None:
        pred_result = predict_with_bundle(bundle, cleaned_pred_df, model_key=batch_model_key)
        st.session_state["batch_prediction_result"] = pred_result

    batch_result: pd.DataFrame | None = st.session_state.get("batch_prediction_result")
    if batch_result is None:
        return

    st.divider()
    st.subheader("일괄 예측 결과 요약")
    total_cnt = len(batch_result)
    fail_cnt = int((batch_result["분류_결과"] == LABEL_FAILURE).sum())
    normal_cnt = int((batch_result["분류_결과"] == LABEL_NORMAL).sum())
    out_cnt = int(batch_result["학습범위_이탈여부"].sum())

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("전체 예측 건수", f"{total_cnt:,}건")
    m2.metric("고장으로 예측", f"{fail_cnt:,}건")
    m3.metric("정상으로 예측", f"{normal_cnt:,}건")
    m4.metric("학습 범위 이탈 건수", f"{out_cnt:,}건")

    if out_cnt > 0:
        st.warning(
            f"⚠️ 학습 데이터 수치 범위를 벗어난 입력이 **{out_cnt}건** 있습니다. "
            "아래 표의 `학습범위_이탈여부` 및 `학습범위_이탈_상세` 열을 확인하세요."
        )

    st.caption(
        "※ 정답이 없는 새 예측 자료이므로 정확도·재현율 등을 계산하지 않습니다. "
        "표시된 `모델_점수`는 `predict_proba` 기반 분류 점수(0.5 이상 시 고장으로 예측)이며 검증된 실제 고장 확률이 아닙니다."
    )

    filter_opt = st.radio(
        "표 필터",
        options=("전체 보기", "고장으로 예측만 보기", "학습 범위 이탈만 보기"),
        horizontal=True,
    )
    view_df = batch_result
    if filter_opt == "고장으로 예측만 보기":
        view_df = batch_result[batch_result["분류_결과"] == LABEL_FAILURE]
    elif filter_opt == "학습 범위 이탈만 보기":
        view_df = batch_result[batch_result["학습범위_이탈여부"]]

    st.dataframe(view_df, use_container_width=True, height=340)

    csv_out = batch_result.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        label="📥 예측 결과 전체 CSV 다운로드",
        data=csv_out,
        file_name=f"예측결과_{file_label}.csv",
        mime="text/csv",
        type="primary",
    )

    # 시각화 그래프 2종
    st.subheader("예측 결과 시각화")
    g1, g2 = st.columns(2)
    with g1:
        fig_hist = px.histogram(
            batch_result,
            x="모델_점수",
            color="분류_결과",
            nbins=25,
            color_discrete_map={LABEL_NORMAL: "#2E86AB", LABEL_FAILURE: "#D9534F"},
            title="모델 점수 분포 및 0.5 판정 기준선",
            labels={"모델_점수": "고장 클래스 모델 점수 (predict_proba)", "count": "건수"},
        )
        fig_hist.add_vline(x=POSITIVE_THRESHOLD, line_dash="dash", line_color="black")
        fig_hist.update_layout(height=340)
        st.plotly_chart(fig_hist, use_container_width=True)

    with g2:
        fig_scatter = px.scatter(
            batch_result,
            x="토크_Nm",
            y="공구사용시간_min",
            color="분류_결과",
            symbol="학습범위_이탈여부",
            hover_data=["사례ID", "제품유형", "회전속도_rpm", "모델_점수"]
            if "사례ID" in batch_result.columns
            else ["제품유형", "회전속도_rpm", "모델_점수"],
            color_discrete_map={LABEL_NORMAL: "#2E86AB", LABEL_FAILURE: "#D9534F"},
            title="토크 vs 공구사용시간 분포 (분류 결과 및 범위 이탈 표시)",
        )
        fig_scatter.update_layout(height=340)
        st.plotly_chart(fig_scatter, use_container_width=True)


def main() -> None:
    _init_session_state()

    screen_key = st.radio(
        "화면 이동",
        options=list(SCREEN_OPTIONS.keys()),
        format_func=lambda k: SCREEN_OPTIONS[k],
        horizontal=True,
        label_visibility="collapsed",
        key="active_screen",
    )

    _render_top_bar_with_manual(screen_key)
    _render_sidebar_status()

    st.divider()

    if screen_key == "train":
        _render_train_screen()
    elif screen_key == "eval":
        _render_eval_screen()
    elif screen_key == "single":
        _render_single_screen()
    elif screen_key == "batch":
        _render_batch_screen()


if __name__ == "__main__":
    main()
