# PipeEye (배관 공사 성과심사 사진 평가 프로그램)

PipeEye는 배관 공사 성과심사를 위한 사진 데이터를 자동으로 평가하고 분석하는 도구입니다. OpenCV를 이용한 전처리와 Google Gemini AI를 활용한 하이브리드 분석 방식을 통해 사진의 적합성을 판정합니다.

## 주요 기능

- **이미지 분석 (`analyze`)**: 개별 사진 또는 폴더 내의 사진들이 배관 공사 성과심사 기준에 부합하는지 평가합니다.
    - 배관 노출 여부 확인
    - 주변 환경 가독성 확인
    - 신뢰도 점수 및 판정 사유 제공
- **시퀀스 분석 (`sequence`)**: 여러 장의 사진이 일관된 공사 과정을 나타내는지, 중복되거나 누락된 단계가 없는지 분석합니다. (예정/구현 중)
- **하이브리드 엔진**: OpenCV를 사용하여 이미지 품질(밝기, 선명도 등)을 먼저 검사하고, 통과된 이미지만 LLM(Gemini)으로 정밀 분석하여 효율성을 높였습니다.

## 설치 방법

본 프로젝트는 Python 3.11 이상과 [Poetry](https://python-poetry.org/)를 사용합니다.

```powershell
# 저장소 복제 후 이동
cd PipeEye

# 의존성 설치
poetry install
```

## 설정

Gemini API를 사용하기 위해 `.env` 파일을 생성하거나 환경 변수를 설정해야 합니다.

1. 프로젝트 루트에 `.env` 파일 생성:
   ```env
   PIPEEYE_GEMINI_API_KEY=your_api_key_here
   PIPEEYE_GEMINI_MODEL=gemini-2.0-flash
   ```

2. 또는 명령행 옵션으로 API 키를 직접 전달할 수 있습니다.

## 사용 방법

### 1. 사진 분석 (Evaluation)

단일 이미지 또는 폴더 전체를 분석합니다.

```powershell
# 폴더 분석
poetry run pipeeye analyze ./testjpg

# 결과를 파일로 저장
poetry run pipeeye analyze ./testjpg --output result.json

# 상세 로그와 함께 실행
poetry run pipeeye analyze ./testjpg -v
```

### 2. 시퀀스 분석 (Sequence)

연속된 사진들의 흐름을 분석합니다.

```powershell
poetry run pipeeye sequence ./testjpg
```

## 프로젝트 구조

- `pipeeye/`: 메인 패키지
    - `analyzers/`: 이미지 분석 로직 (OpenCV, Gemini, Hybrid)
    - `models/`: 데이터 모델 (결과 구조 정의)
    - `prompts/`: AI 분석용 프롬프트
    - `utils/`: 이미지 처리 및 유틸리티
- `test_evaluate.py`: 평가 기능 테스트 스크립트
- `test_sequence.py`: 시퀀스 기능 테스트 스크립트

## 기술 스택

- **Language**: Python 3.11+
- **AI**: Google Gemini AI (Generative AI)
- **Computer Vision**: OpenCV, Pillow
- **CLI**: Typer, Rich
- **Data Validation**: Pydantic v2
