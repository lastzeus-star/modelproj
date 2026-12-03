# TASKS: 설비 고장 분류 앱 구현 작업 목록

- [x] `data/` 폴더 원본 CSV(`설비_학습용.csv`, `설비_새데이터_예측용.csv`, `설비_오류확인용.csv`) 구조 및 통계 확인 (원본 수정 금지)
- [x] `PRD.md`, `TASKS.md`, `STATUS.md`, `AGENTS.md` 작성
- [x] `src/` 모듈 구현 (학습·평가·검증·예측 로직과 Streamlit UI 완전 분리)
  - [x] `src/constants.py`: 열 정의, 제품유형 허용값, 모델 설정, 상태 키
  - [x] `src/validation.py`: 학습/예측 CSV 및 단건 입력 검증, 학습 범위 이탈 체크
  - [x] `src/ml_pipeline.py`: 80/20 층화 분할, 학습 데이터 전용 전처리 `fit`, DecisionTree & 추천 모델 학습, 평가 지표 및 기준 모델 비교, 예측 및 CSV 생성
  - [x] `src/manuals.py`: 우측 상단 화면별 사용 매뉴얼 및 LaTeX 수식 정의
- [x] `app.py` 구현 (Streamlit UI, 상태 초기화 규칙, 우측 상단 매뉴얼/수식, 표·그래프·CSV 다운로드)
- [x] `requirements.txt` 및 초보자용 설치·실행 안내(`README.md`) 작성
- [x] 단위 테스트(`tests/test_pipeline.py`, `tests/test_app_ui.py`) 작성 및 실제 데이터로 학습·예측·오류 검증 실행
- [x] 검증 결과 및 남은 한계를 `STATUS.md`에 기록
