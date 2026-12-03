# PRD: 설비 고장 분류 앱 (Equipment Failure Classification App)

## 1. 목적 및 배경
- 사내 PC(Windows 11, Python 3.13, VS Code)에서 Streamlit으로 실행하는 로컬 설비 고장 분류 웹 앱.
- 프로그래밍 초보자도 쉽게 학습, 성능 비교, 단건/일괄 예측, 오류 확인, 결과 CSV 다운로드를 수행할 수 있도록 직관적인 한국어 UI와 우측 상단 화면별 매뉴얼 및 수식을 제공한다.
- 외부 AI API를 사용하지 않고 로컬 머신러닝(`scikit-learn`)만 사용한다.

## 2. 범위 및 비범위
- **포함**:
  - 학습 데이터 탐색(표, 정상/고장 건수, 변수 범위 확인)
  - `DecisionTreeClassifier` 기본 모델 + 추천 모델(`HistGradientBoostingClassifier`) 학습 및 80/20 층화 분할 평가
  - 평가 지표(정확도, 고장 재현율, 정밀도, F1, 혼동표) 및 전부 정상 예측 기준 모델과 비교
  - 단건 직접 입력 예측 및 새 CSV 일괄 예측 (`predict_proba >= 0.5` 기준)
  - 입력 검증(필수 열 누락, 빈값, 잘못된 숫자, 제품유형 오류) 및 학습 범위 이탈 입력 별도 표시
  - 입력값·분류 결과·모델 점수 시각화(표/그래프) 및 예측 결과 CSV 다운로드
  - 우측 상단 화면별 사용 매뉴얼 및 수식 정리
- **제외(하지 않는 것)**:
  - 고장까지 남은 시간(RUL) 예측
  - 실제 설비 제어 또는 자동 조치
  - 정답 없는 예측 데이터의 정확도 계산
  - 모델 점수를 검증된 실제 고장 확률로 표현

## 3. 데이터 및 모델 명세
- **입력 변수(6개)**: `제품유형`(L/M/H, `OneHotEncoder`), `대기온도_K`, `공정온도_K`, `회전속도_rpm`, `토크_Nm`, `공구사용시간_min`
- **제외 열**: `사례ID`, `고장여부`
- **정답 열**: `고장여부` (0=정상, 1=고장)
- **데이터 분할**: `train_test_split(..., test_size=0.2, stratify=y, random_state=42)`
- **전처리**: `OneHotEncoder` 등 전처리는 학습 자료(80%)에만 `fit`한다.
- **필수 모델**: `DecisionTreeClassifier(max_depth=4, min_samples_leaf=20, class_weight='balanced', random_state=42)`
- **추천 모델**: `HistGradientBoostingClassifier(max_depth=6, min_samples_leaf=20, class_weight='balanced', random_state=42)` (불균형 데이터에서 오경보를 줄이고 F1·정밀도를 크게 개선하기 위함)

## 4. 핵심 상태 관리 규칙
1. 학습 실행 전에는 단건/일괄 예측을 실행할 수 없다.
2. 학습 자료가 변경되면 이전 학습 모델과 모든 예측 결과를 초기화한다.
3. 예측용 CSV 파일이 변경되면 이전 일괄 예측 결과를 초기화한다.
