"""공통 상수, 열 이름, 모델 정의 및 라벨 규칙."""

from dataclasses import dataclass

ID_COLUMN = "사례ID"
CATEGORICAL_COLUMN = "제품유형"
VALID_PRODUCT_TYPES = ("L", "M", "H")

NUMERIC_COLUMNS = (
    "대기온도_K",
    "공정온도_K",
    "회전속도_rpm",
    "토크_Nm",
    "공구사용시간_min",
)

FEATURE_COLUMNS = (CATEGORICAL_COLUMN, *NUMERIC_COLUMNS)
TARGET_COLUMN = "고장여부"

DEFAULT_TRAIN_PATH = "data/설비_학습용.csv"
DEFAULT_PRED_PATH = "data/설비_새데이터_예측용.csv"
DEFAULT_ERROR_PATH = "data/설비_오류확인용.csv"

RANDOM_STATE = 42
TEST_SIZE = 0.2
POSITIVE_THRESHOLD = 0.5

LABEL_NORMAL = "정상으로 예측"
LABEL_FAILURE = "고장으로 예측"


@dataclass(frozen=True)
class NumericFeatureSpec:
    """수치형 입력 변수의 UI 기본값 및 설명 메타데이터."""

    column: str
    label: str
    unit: str
    default_value: float
    step: float
    help_text: str


NUMERIC_SPECS: tuple[NumericFeatureSpec, ...] = (
    NumericFeatureSpec(
        column="대기온도_K",
        label="대기온도 (K)",
        unit="K",
        default_value=300.0,
        step=0.1,
        help_text="설비 주변 공기 온도 (절대온도 K, 예: 300.0 K ≈ 26.85 °C)",
    ),
    NumericFeatureSpec(
        column="공정온도_K",
        label="공정온도 (K)",
        unit="K",
        default_value=310.0,
        step=0.1,
        help_text="가공 공정 중 측정된 설비 온도 (절대온도 K)",
    ),
    NumericFeatureSpec(
        column="회전속도_rpm",
        label="회전속도 (rpm)",
        unit="rpm",
        default_value=1500.0,
        step=10.0,
        help_text="주축(스핀들) 분당 회전수",
    ),
    NumericFeatureSpec(
        column="토크_Nm",
        label="토크 (Nm)",
        unit="Nm",
        default_value=40.0,
        step=0.5,
        help_text="설비 구동축에 걸리는 회전력",
    ),
    NumericFeatureSpec(
        column="공구사용시간_min",
        label="공구사용시간 (min)",
        unit="min",
        default_value=100.0,
        step=1.0,
        help_text="공구 교체 후 누적 사용 시간(분)",
    ),
)

MODEL_KEY_DECISION_TREE = "decision_tree"
MODEL_KEY_HIST_GB = "hist_gb"

MODEL_DISPLAY_NAMES = {
    MODEL_KEY_DECISION_TREE: "의사결정나무 (필수 기본 모델)",
    MODEL_KEY_HIST_GB: "히스토그램 그래디언트 부스팅 (추천 모델)",
}
