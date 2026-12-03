"""우측 상단 화면별 사용 매뉴얼 및 핵심 수식 정리 콘텐츠."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FormulaItem:
    """수식 제목, LaTeX 수식, 초보자용 설명."""

    title: str
    latex: str
    explanation: str


@dataclass(frozen=True)
class ScreenManual:
    """각 화면 우측 상단에 표시할 매뉴얼 및 수식."""

    screen_title: str
    steps: tuple[str, ...]
    cautions: tuple[str, ...]
    formulas: tuple[FormulaItem, ...]


COMMON_FORMULAS: tuple[FormulaItem, ...] = (
    FormulaItem(
        title="1) 제품유형 One-Hot 인코딩",
        latex=r"\mathbf{x}_{\text{type}} = [\mathbb{I}(\text{type}=\text{L}),\; \mathbb{I}(\text{type}=\text{M}),\; \mathbb{I}(\text{type}=\text{H})] \in \{0,1\}^3",
        explanation="문자열 제품유형(L/M/H)을 숫자로 바꿉니다. 인코더 기준은 80% 학습 데이터에만 fit합니다.",
    ),
    FormulaItem(
        title="2) 의사결정나무 지니 불순도 (Gini Impurity)",
        latex=r"G(t) = 1 - \sum_{c \in \{0,1\}} p(c \mid t)^2",
        explanation="노드 t에서 정상(0)과 고장(1)이 섞여 있을수록 값이 커지며, 분기 후 불순도 감소량이 최대가 되는 기준을 찾습니다.",
    ),
    FormulaItem(
        title="3) 불균형 데이터 클래스 가중치 (class_weight='balanced')",
        latex=r"w_c = \frac{N_{\text{train}}}{2 \cdot N_c}, \quad c \in \{0,1\}",
        explanation="고장(1) 건수가 훨씬 적을 때 소수 클래스인 고장 사례에 더 큰 가중치를 부여해 놓친 고장을 줄입니다.",
    ),
    FormulaItem(
        title="4) 추천 모델: 히스토그램 그래디언트 부스팅 (HistGradientBoosting)",
        latex=r"F_m(x) = F_{m-1}(x) + \eta \, h_m(x), \quad \text{score}(x) = \sigma(F_M(x)) = \frac{1}{1 + e^{-F_M(x)}}",
        explanation="여러 개의 얕은 결정트리를 순차적으로 더해 이전 오차를 보완합니다. 다수 오경보를 줄이고 정밀도·F1을 높이는 데 유리합니다.",
    ),
    FormulaItem(
        title="5) 분류 판정 규칙 (임계값 0.5)",
        latex=r"\hat{y}(x) = \begin{cases} \text{고장으로 예측} & \text{if } \text{score}(x) \ge 0.5 \\ \text{정상으로 예측} & \text{if } \text{score}(x) < 0.5 \end{cases}",
        explanation="predict_proba로 얻은 고장 클래스 점수가 0.5 이상이면 고장으로 예측합니다. 이 점수는 검증된 실제 고장 확률이 아닌 모델 내부 분류 점수입니다.",
    ),
    FormulaItem(
        title="6) 평가 지표 (정확도·정밀도·고장 재현율·F1)",
        latex=(
            r"\text{Accuracy} = \frac{TP + TN}{TP + TN + FP + FN}, \quad "
            r"\text{Precision} = \frac{TP}{TP + FP}, \quad "
            r"\text{Recall} = \frac{TP}{TP + FN}, \quad "
            r"F_1 = \frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}"
        ),
        explanation="FN은 놓친 고장(실제 고장을 정상으로 잘못 예측), FP는 오경보(실제 정상을 고장으로 잘못 예측) 건수입니다.",
    ),
    FormulaItem(
        title="7) 기준 모델(전부 정상 예측) 비교 수식",
        latex=r"\text{Accuracy}_{\text{base}} = \frac{N_{\text{normal}}}{N_{\text{eval}}}, \quad \text{Recall}_{\text{base}} = 0, \quad F_{1,\text{base}} = 0",
        explanation="고장이 드문 데이터에서는 모두 정상이라고 찍어도 정확도는 높아 보이지만, 고장을 단 1건도 찾지 못합니다(재현율 0%).",
    ),
)


SCREEN_MANUALS: dict[str, ScreenManual] = {
    "train": ScreenManual(
        screen_title="화면 1: 데이터 확인 및 모델 학습",
        steps=(
            "기본 학습 파일(data/설비_학습용.csv)을 사용하거나 새 학습용 CSV를 업로드합니다.",
            "표와 정상(0)·고장(1) 건수를 확인한 뒤 '모델 학습하기' 버튼을 누릅니다.",
            "학습 자료가 바뀌면 이전 학습 모델과 모든 예측 결과는 자동으로 초기화됩니다.",
        ),
        cautions=(
            "입력 6개(제품유형, 대기온도_K, 공정온도_K, 회전속도_rpm, 토크_Nm, 공구사용시간_min)와 정답(고장여부)만 검증 후 학습에 사용합니다.",
            "사례ID와 고장여부는 학습 입력(X)에서 제외되며, 전처리(OneHotEncoder)는 80% 학습 자료에만 fit합니다.",
        ),
        formulas=COMMON_FORMULAS[:4],
    ),
    "eval": ScreenManual(
        screen_title="화면 2: 별도 평가 결과 및 모델 비교",
        steps=(
            "학습 시 분리한 20% 별도 평가 자료(random_state=42, 층화 분할)의 성능을 확인합니다.",
            "의사결정나무(필수 모델)와 추천 모델(HistGradientBoosting)의 정확도·고장 재현율·정밀도·F1을 비교합니다.",
            "혼동표에서 놓친 고장(FN)과 오경보(FP) 건수를 확인하고, 전부 정상 예측 기준 모델과 차이를 살펴봅니다.",
        ),
        cautions=(
            "고장 분류에서는 단순 정확도보다 '고장 재현율(놓친 고장 최소화)'과 '정밀도(오경보 관리)'의 균형이 중요합니다.",
            "고장까지 남은 시간(RUL) 예측이나 설비 자동 제어는 수행하지 않습니다.",
        ),
        formulas=COMMON_FORMULAS[5:],
    ),
    "single": ScreenManual(
        screen_title="화면 3: 단건 조건 직접 입력 예측",
        steps=(
            "먼저 화면 1에서 모델을 학습해야 예측 버튼이 활성화됩니다.",
            "예측에 사용할 학습 모델(의사결정나무 또는 추천 모델)을 선택합니다.",
            "제품유형(L/M/H)과 5개 운전 조건을 입력하고 '단건 예측 실행'을 누릅니다.",
            "학습 범위를 벗어난 수치를 입력하면 경고 배지로 별도 표시됩니다.",
        ),
        cautions=(
            "모델 점수는 0.5 이상이면 '고장으로 예측', 미만이면 '정상으로 예측'으로 표시됩니다.",
            "모델 점수를 검증된 실제 고장 확률로 해석하지 마세요.",
        ),
        formulas=(COMMON_FORMULAS[4], COMMON_FORMULAS[0]),
    ),
    "batch": ScreenManual(
        screen_title="화면 4: 새 CSV 일괄 예측 및 오류 확인",
        steps=(
            "먼저 모델을 학습한 뒤, 기본 예측용 CSV 또는 직접 준비한 CSV를 선택·업로드합니다.",
            "오류 확인이 필요할 때는 '설비_오류확인용.csv'를 선택해 누락·문자열·제품유형 오류 안내를 확인할 수 있습니다.",
            "예측 파일이 바뀌면 이전 일괄 예측 결과는 즉시 초기화됩니다.",
            "예측이 끝나면 표·그래프로 확인하고 결과 CSV를 다운로드합니다.",
        ),
        cautions=(
            "정답이 없는 예측 자료로는 정확도·재현율 등을 절대 계산하지 않습니다.",
            "학습 데이터 범위를 벗어난 행은 '학습범위_이탈여부'와 '학습범위_이탈_상세'에 별도로 표시됩니다.",
        ),
        formulas=(COMMON_FORMULAS[4], COMMON_FORMULAS[5], COMMON_FORMULAS[6]),
    ),
}
