"""CSV 로딩, 입력 스키마·값 검증 및 학습 범위 이탈 탐지 모듈."""

from __future__ import annotations

import io
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from src.constants import (
    CATEGORICAL_COLUMN,
    FEATURE_COLUMNS,
    ID_COLUMN,
    NUMERIC_COLUMNS,
    TARGET_COLUMN,
    VALID_PRODUCT_TYPES,
)

_EMPTY_TOKENS = {"", "nan", "none", "null", "na", "n/a"}


@dataclass(frozen=True)
class ValidationIssue:
    """검증 과정에서 발견된 단일 오류 항목."""

    row_number: int | None
    case_id: str | None
    column: str | None
    value: str | None
    issue_type: str
    message: str


@dataclass
class ValidationResult:
    """데이터프레임 또는 단건 입력 검증 결과."""

    is_valid: bool
    cleaned_df: pd.DataFrame | None
    issues: list[ValidationIssue]
    summary_messages: list[str]

    def to_dataframe(self) -> pd.DataFrame:
        """오류 목록을 표 형태로 변환한다."""
        if not self.issues:
            return pd.DataFrame(
                columns=["데이터 행", "사례ID", "열 이름", "입력값", "오류 유형", "안내 메시지"]
            )
        rows = [
            {
                "데이터 행": issue.row_number if issue.row_number is not None else "-",
                "사례ID": issue.case_id or "-",
                "열 이름": issue.column or "-",
                "입력값": issue.value if issue.value is not None else "-",
                "오류 유형": issue.issue_type,
                "안내 메시지": issue.message,
            }
            for issue in self.issues
        ]
        return pd.DataFrame(rows)


def read_csv_bytes(raw_bytes: bytes) -> pd.DataFrame:
    """바이트 데이터를 문자열 원형 그대로 DataFrame으로 읽는다.

    Windows Excel 등에서 저장한 UTF-8/CP949/EUC-KR 인코딩을 순차적으로 시도한다.
    """
    if not raw_bytes or not raw_bytes.strip():
        raise ValueError("업로드한 CSV 파일이 비어 있습니다.")

    last_error: Exception | None = None
    for encoding in ("utf-8-sig", "utf-8", "cp949", "euc-kr"):
        try:
            text = raw_bytes.decode(encoding)
            return pd.read_csv(
                io.StringIO(text),
                dtype=str,
                keep_default_na=False,
            )
        except (UnicodeDecodeError, pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
            last_error = exc
            continue

    raise ValueError(
        f"CSV 파일을 해석할 수 없습니다. UTF-8 또는 CP949(CSV 쉼표로 분리) 형식인지 확인하세요. ({last_error})"
    )


def read_csv_path(file_path: str | Path) -> pd.DataFrame:
    """로컬 경로의 CSV 파일을 원본 수정 없이 읽는다."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"CSV 파일을 찾을 수 없습니다: {path}")
    return read_csv_bytes(path.read_bytes())


def _is_empty_cell(raw_val: Any) -> bool:
    if raw_val is None:
        return True
    if isinstance(raw_val, float) and math.isnan(raw_val):
        return True
    return str(raw_val).strip().lower() in _EMPTY_TOKENS


def _parse_finite_float(raw_val: Any) -> float | None:
    if isinstance(raw_val, bool):
        return None
    text = str(raw_val).strip()
    if text.lower() in _EMPTY_TOKENS:
        return None
    try:
        num = float(text)
    except ValueError:
        return None
    if not math.isfinite(num):
        return None
    return num


def _parse_binary_target(raw_val: Any) -> int | None:
    num = _parse_finite_float(raw_val)
    if num is None:
        return None
    if num in (0.0, 1.0):
        return int(num)
    return None


def validate_dataset(raw_df: pd.DataFrame, require_target: bool) -> ValidationResult:
    """학습용 또는 예측용 DataFrame의 필수 열, 빈값, 숫자, 제품유형 등을 검증한다."""
    issues: list[ValidationIssue] = []

    if raw_df is None or raw_df.empty or len(raw_df.columns) == 0:
        issues.append(
            ValidationIssue(
                row_number=None,
                case_id=None,
                column=None,
                value=None,
                issue_type="빈 데이터",
                message="데이터 행이 없습니다. 최소 1개 이상의 데이터 행이 필요합니다.",
            )
        )
        return ValidationResult(
            is_valid=False,
            cleaned_df=None,
            issues=issues,
            summary_messages=["데이터 행이 비어 있습니다."],
        )

    required_cols = list(FEATURE_COLUMNS) + ([TARGET_COLUMN] if require_target else [])
    missing_cols = [col for col in required_cols if col not in raw_df.columns]
    if missing_cols:
        msg = f"필수 열이 누락되었습니다: {', '.join(missing_cols)}"
        issues.append(
            ValidationIssue(
                row_number=None,
                case_id=None,
                column=", ".join(missing_cols),
                value=None,
                issue_type="필수 열 누락",
                message=msg,
            )
        )
        return ValidationResult(
            is_valid=False,
            cleaned_df=None,
            issues=issues,
            summary_messages=[msg],
        )

    has_id_col = ID_COLUMN in raw_df.columns
    cleaned_rows: list[dict[str, Any]] = []

    for idx, (_, row) in enumerate(raw_df.iterrows(), start=1):
        case_id = str(row[ID_COLUMN]).strip() if has_id_col else None
        if case_id == "":
            case_id = None

        row_valid = True
        parsed_row: dict[str, Any] = {}
        if has_id_col:
            parsed_row[ID_COLUMN] = case_id or f"행-{idx}"

        # 1. 제품유형 검증
        raw_ptype = row[CATEGORICAL_COLUMN]
        if _is_empty_cell(raw_ptype):
            row_valid = False
            issues.append(
                ValidationIssue(
                    row_number=idx,
                    case_id=case_id,
                    column=CATEGORICAL_COLUMN,
                    value="(빈값)",
                    issue_type="빈값 오류",
                    message=f"{idx}번째 행의 '{CATEGORICAL_COLUMN}'이(가) 비어 있습니다. L, M, H 중 하나를 입력하세요.",
                )
            )
        else:
            ptype = str(raw_ptype).strip()
            if ptype not in VALID_PRODUCT_TYPES:
                row_valid = False
                issues.append(
                    ValidationIssue(
                        row_number=idx,
                        case_id=case_id,
                        column=CATEGORICAL_COLUMN,
                        value=ptype,
                        issue_type="제품유형 오류",
                        message=(
                            f"{idx}번째 행의 '{CATEGORICAL_COLUMN}' 값 '{ptype}'은(는) 허용되지 않습니다. "
                            f"허용값: {', '.join(VALID_PRODUCT_TYPES)}"
                        ),
                    )
                )
            else:
                parsed_row[CATEGORICAL_COLUMN] = ptype

        # 2. 수치형 입력 5개 검증
        for col in NUMERIC_COLUMNS:
            raw_num = row[col]
            if _is_empty_cell(raw_num):
                row_valid = False
                issues.append(
                    ValidationIssue(
                        row_number=idx,
                        case_id=case_id,
                        column=col,
                        value="(빈값)",
                        issue_type="빈값 오류",
                        message=f"{idx}번째 행의 '{col}' 값이 비어 있습니다. 숫자를 입력하세요.",
                    )
                )
                continue

            parsed_num = _parse_finite_float(raw_num)
            if parsed_num is None:
                row_valid = False
                issues.append(
                    ValidationIssue(
                        row_number=idx,
                        case_id=case_id,
                        column=col,
                        value=str(raw_num).strip(),
                        issue_type="잘못된 숫자",
                        message=(
                            f"{idx}번째 행의 '{col}' 값 '{str(raw_num).strip()}'을(를) 숫자로 변환할 수 없습니다."
                        ),
                    )
                )
            else:
                parsed_row[col] = parsed_num

        # 3. 정답 열(고장여부) 검증 (학습용 데이터 전용)
        if require_target:
            raw_target = row[TARGET_COLUMN]
            if _is_empty_cell(raw_target):
                row_valid = False
                issues.append(
                    ValidationIssue(
                        row_number=idx,
                        case_id=case_id,
                        column=TARGET_COLUMN,
                        value="(빈값)",
                        issue_type="빈값 오류",
                        message=f"{idx}번째 행의 '{TARGET_COLUMN}' 값이 비어 있습니다. 0(정상) 또는 1(고장)을 입력하세요.",
                    )
                )
            else:
                parsed_target = _parse_binary_target(raw_target)
                if parsed_target is None:
                    row_valid = False
                    issues.append(
                        ValidationIssue(
                            row_number=idx,
                            case_id=case_id,
                            column=TARGET_COLUMN,
                            value=str(raw_target).strip(),
                            issue_type="정답 값 오류",
                            message=(
                                f"{idx}번째 행의 '{TARGET_COLUMN}' 값 '{str(raw_target).strip()}'이(가) 올바르지 않습니다. "
                                "0(정상) 또는 1(고장)만 허용됩니다."
                            ),
                        )
                    )
                else:
                    parsed_row[TARGET_COLUMN] = parsed_target

        if row_valid:
            cleaned_rows.append(parsed_row)

    if issues:
        issue_counts: dict[str, int] = {}
        for item in issues:
            issue_counts[item.issue_type] = issue_counts.get(item.issue_type, 0) + 1
        summary = [f"{k}: {v}건" for k, v in issue_counts.items()]
        return ValidationResult(
            is_valid=False,
            cleaned_df=None,
            issues=issues,
            summary_messages=summary,
        )

    cleaned_df = pd.DataFrame(cleaned_rows)

    if require_target:
        class_counts = cleaned_df[TARGET_COLUMN].value_counts().to_dict()
        if 0 not in class_counts or 1 not in class_counts:
            msg = "학습 데이터에는 정상(0)과 고장(1) 사례가 모두 포함되어야 합니다."
            issues.append(
                ValidationIssue(
                    row_number=None,
                    case_id=None,
                    column=TARGET_COLUMN,
                    value=str(class_counts),
                    issue_type="클래스 부족",
                    message=msg,
                )
            )
            return ValidationResult(
                is_valid=False,
                cleaned_df=None,
                issues=issues,
                summary_messages=[msg],
            )
        if min(class_counts[0], class_counts[1]) < 2:
            msg = "층화 분할(80:20)을 위해 정상(0)과 고장(1) 각각 최소 2건 이상이 필요합니다."
            issues.append(
                ValidationIssue(
                    row_number=None,
                    case_id=None,
                    column=TARGET_COLUMN,
                    value=str(class_counts),
                    issue_type="클래스 건수 부족",
                    message=msg,
                )
            )
            return ValidationResult(
                is_valid=False,
                cleaned_df=None,
                issues=issues,
                summary_messages=[msg],
            )

    return ValidationResult(
        is_valid=True,
        cleaned_df=cleaned_df,
        issues=[],
        summary_messages=["모든 입력 검증을 통과했습니다."],
    )


def validate_single_input(record: dict[str, Any]) -> ValidationResult:
    """단건 직접 입력 딕셔너리를 동일한 검증 규칙으로 확인한다."""
    str_record = {
        col: ("" if record.get(col) is None else str(record.get(col)))
        for col in FEATURE_COLUMNS
    }
    return validate_dataset(pd.DataFrame([str_record]), require_target=False)


def check_out_of_range(
    df: pd.DataFrame,
    feature_bounds: dict[str, tuple[float, float]],
) -> pd.DataFrame:
    """학습 데이터의 수치 범위를 벗어난 입력 행과 변수별 상세 사유를 판별한다."""
    out_flags: list[bool] = []
    out_counts: list[int] = []
    out_details: list[str] = []

    for _, row in df.iterrows():
        reasons: list[str] = []
        for col in NUMERIC_COLUMNS:
            if col not in feature_bounds:
                continue
            min_val, max_val = feature_bounds[col]
            val = float(row[col])
            if val < min_val:
                reasons.append(f"{col}({val:g} < 학습 최소 {min_val:g})")
            elif val > max_val:
                reasons.append(f"{col}({val:g} > 학습 최대 {max_val:g})")

        out_flags.append(len(reasons) > 0)
        out_counts.append(len(reasons))
        out_details.append(", ".join(reasons) if reasons else "학습 범위 내")

    return pd.DataFrame(
        {
            "학습범위_이탈여부": out_flags,
            "이탈_변수수": out_counts,
            "학습범위_이탈_상세": out_details,
        },
        index=df.index,
    )
