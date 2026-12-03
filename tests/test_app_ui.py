"""Streamlit AppTest 기반 화면 전환, 버튼 비활성화, 상태 초기화 검증."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def test_streamlit_app_full_flow() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()
    assert not at.exception

    # 1. 학습 전 예측 화면 진입 시 버튼 비활성화 확인
    at.radio(key="active_screen").set_value("single").run()
    assert not at.exception
    assert at.button[0].disabled is True

    at.radio(key="active_screen").set_value("batch").run()
    assert not at.exception
    batch_btns = [b for b in at.button if "일괄 예측" in b.label]
    assert batch_btns and batch_btns[0].disabled is True

    # 2. 학습 화면에서 모델 학습 실행
    at.radio(key="active_screen").set_value("train").run()
    train_btn = [b for b in at.button if "모델 학습하기" in b.label][0]
    train_btn.click().run()
    assert not at.exception
    assert at.session_state["training_bundle"] is not None

    # 3. 평가 화면 렌더링 확인
    at.radio(key="active_screen").set_value("eval").run()
    assert not at.exception

    # 4. 단건 예측 실행 및 입력 수치 변경 반영 확인
    at.radio(key="active_screen").set_value("single").run()
    assert not at.exception
    run_single_btn = [b for b in at.button if "단건 예측 실행" in b.label][0]
    assert run_single_btn.disabled is False

    at.selectbox(key="single_widget_product_type").set_value("H").run()
    at.number_input(key="single_widget_토크_Nm").set_value(72.5).run()
    at.number_input(key="single_widget_공구사용시간_min").set_value(225.0).run()

    # 모델 변경 시에도 입력 수치가 초기화되지 않아야 함
    at.selectbox(key="single_model_key").set_value("hist_gb").run()
    assert at.number_input(key="single_widget_토크_Nm").value == 72.5

    run_single_btn = [b for b in at.button if "단건 예측 실행" in b.label][0]
    run_single_btn.click().run()
    assert not at.exception
    res = at.session_state["single_prediction_result"]
    assert res is not None
    assert res.iloc[0]["제품유형"] == "H"
    assert float(res.iloc[0]["토크_Nm"]) == 72.5
    assert float(res.iloc[0]["공구사용시간_min"]) == 225.0

    # 5. 일괄 예측 실행 후 예측 파일 변경 시 결과 초기화 및 오류 파일 확인
    at.radio(key="active_screen").set_value("batch").run()
    assert not at.exception
    run_batch_btn = [b for b in at.button if "일괄 예측" in b.label][0]
    assert run_batch_btn.disabled is False
    run_batch_btn.click().run()
    assert not at.exception
    assert at.session_state["batch_prediction_result"] is not None

    # 오류 확인용 파일로 전환 시 이전 일괄 예측 결과가 초기화되어야 함
    at.radio(key="batch_source_choice").set_value(
        "오류 확인용 테스트 (data/설비_오류확인용.csv)"
    ).run()
    assert not at.exception
    assert at.session_state["batch_prediction_result"] is None

    # 6. 신규 학습 데이터 업로드(병합/단독) 시 기존 학습 모델과 예측 결과 초기화 확인
    at.radio(key="active_screen").set_value("train").run()
    assert not at.exception
    assert at.session_state["training_bundle"] is not None

    new_train_csv = (
        "사례ID,제품유형,대기온도_K,공정온도_K,회전속도_rpm,토크_Nm,공구사용시간_min,고장여부\n"
        "NEW-1,L,300.0,310.0,1500,40.0,50,0\n"
        "NEW-2,M,301.0,311.0,1450,55.0,120,0\n"
        "NEW-3,H,302.0,312.0,1380,68.0,210,1\n"
        "NEW-4,L,303.0,313.0,1320,72.0,220,1\n"
    ).encode("utf-8-sig")
    at.session_state["uploaded_train_bytes"] = new_train_csv
    at.session_state["uploaded_train_name"] = "신규학습.csv"
    at.run()
    assert not at.exception
    assert at.session_state["training_bundle"] is None
    assert at.session_state["single_prediction_result"] is None
    assert at.session_state["batch_prediction_result"] is None
