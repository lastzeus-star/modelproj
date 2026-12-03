# 설비 고장 분류 앱 (초보자용 설치 및 실행 안내)

이 프로그램은 사내 PC(Windows 11, VS Code, Python 3.13)에서 **외부 AI API 없이** 로컬 머신러닝(`scikit-learn`)으로 설비 고장 여부를 분류하는 Streamlit 웹 앱입니다.

---

## 1. 사전 준비 (최초 1회)
1. **Python 3.13 설치 확인**: Windows 검색에서 `cmd` 또는 `PowerShell`을 열고 아래를 입력합니다.
   ```powershell
   py -3.13 --version
   ```
   `Python 3.13.x`가 나오면 준비 완료입니다.
2. **VS Code에서 프로젝트 폴더 열기**:
   - VS Code 실행 → `파일(File)` → `폴더 열기(Open Folder)` → `modelaroj` 폴더 선택
   - 상단 메뉴 `터미널(Terminal)` → `새 터미널(New Terminal)` 클릭

---

## 2. 가상환경 생성 및 패키지 설치 (최초 1회)
VS Code 터미널에 아래 명령어를 한 줄씩 복사해 실행하세요.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

> **참고**: 만약 PowerShell에서 `Activate.ps1` 실행 보안 오류가 나면 아래 명령을 먼저 실행한 뒤 다시 활성화하세요.
> ```powershell
> Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
> ```

---

## 3. 앱 실행 방법
가상환경이 활성화된(`(.venv)` 표시가 보이는) 터미널에서 아래 명령을 실행합니다.

```powershell
streamlit run app.py
```

잠시 후 웹 브라우저가 자동으로 열리며 `http://localhost:8501` 주소로 앱이 표시됩니다.
종료하려면 터미널에서 `Ctrl + C`를 누르세요.

---

## 4. 화면별 사용 요약
1. **1. 학습 데이터 & 모델 학습**: `data/설비_학습용.csv`의 정상·고장 건수를 확인하고 `🚀 모델 학습하기` 버튼을 누릅니다.
2. **2. 평가 결과 & 모델 비교**: 별도 20% 평가 데이터 기준 정확도·고장 재현율·정밀도·F1, 혼동표(놓친 고장/오경보), 전부 정상 예측 기준 모델과 비교합니다.
   - 필수 모델: `DecisionTreeClassifier`
   - 추천 모델: `HistGradientBoostingClassifier`
3. **3. 단건 직접 입력 예측**: 6개 조건을 입력해 고장 여부(`모델 점수 >= 0.5`)를 예측합니다.
4. **4. 새 CSV 일괄 예측 & 오류 확인**: `설비_새데이터_예측용.csv` 또는 `설비_오류확인용.csv` 등을 불러와 오류를 검증하고 예측 결과 CSV를 내려받습니다.
5. **우측 상단 `📖 사용 매뉴얼 & 수식`**: 어느 화면에서나 현재 화면 매뉴얼과 수식을 바로 확인할 수 있습니다.

---

## 5. 주의 및 제한 사항
- **원본 데이터 보호**: `data/` 폴더의 원본 CSV는 절대 수정하지 않습니다.
- **모델 점수 해석**: `predict_proba` 값은 모델 내부 분류 점수이며 검증된 실제 고장 확률이 아닙니다.
- **미지원 기능**: 고장까지 남은 시간(RUL) 예측 및 실제 설비 자동 제어·조치는 수행하지 않습니다.
