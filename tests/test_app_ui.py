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

    # 4. 단건 예측 실행 확인
    at.radio(key="active_screen").set_value("single").run()
    assert not at.exception
    assert at.button[0].disabled is False
    at.button[0].click().run()
    assert not at.exception
    assert at.session_state["single_prediction_result"] is not None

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
