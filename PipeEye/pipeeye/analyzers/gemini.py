"""Gemini 2.0 Flash 기반 이미지 분석기."""

import json
import logging
import re
from pathlib import Path

from google import genai
from PIL import Image

from pipeeye.analyzers.base import ImageAnalyzer
from pipeeye.config import Settings, get_settings
from pipeeye.models.result import EvaluationResult, Verdict
from pipeeye.prompts.evaluation import EVALUATION_PROMPT, SYSTEM_PROMPT
from pipeeye.utils.image import load_and_resize

logger = logging.getLogger(__name__)


def _parse_response(text: str, image_path: Path) -> EvaluationResult:
    """Gemini 응답 텍스트를 EvaluationResult로 파싱합니다."""
    # JSON 블록 추출 (```json ... ``` 또는 순수 JSON)
    json_match = re.search(r"```json\s*(.*?)\s*```", text, re.DOTALL)
    json_str = json_match.group(1) if json_match else text.strip()

    data = json.loads(json_str)

    verdict = Verdict.PASS if data["verdict"] == "PASS" else Verdict.FAIL
    return EvaluationResult(
        file_path=image_path,
        verdict=verdict,
        pipe_visible=data.get("pipe_visible", False),
        environment_visible=data.get("environment_visible", False),
        reasons=data.get("reasons", []),
        confidence=data.get("confidence", 0.0),
    )


class GeminiAnalyzer(ImageAnalyzer):
    """Gemini Vision API를 사용한 이미지 분석기."""

    def __init__(self, api_key: str | None = None, settings: Settings | None = None):
        self._settings = settings or get_settings()
        key = api_key or self._settings.gemini_api_key
        if not key:
            raise ValueError(
                "Gemini API 키가 필요합니다. "
                "GEMINI_API_KEY 환경변수를 설정하거나 .env 파일에 추가하세요."
            )
        self._client = genai.Client(api_key=key)

    async def analyze(self, image_path: Path) -> EvaluationResult:
        """Gemini Vision API로 이미지를 분석합니다."""
        try:
            img = load_and_resize(image_path, self._settings.max_image_size)
            return await self._call_gemini(img, image_path)
        except json.JSONDecodeError as e:
            logger.error("Gemini 응답 JSON 파싱 실패: %s", e)
            return EvaluationResult.make_error(image_path, f"응답 파싱 실패: {e}")
        except Exception as e:
            logger.error("Gemini API 호출 실패: %s", e)
            return EvaluationResult.make_error(image_path, f"API 호출 실패: {e}")

    async def _call_gemini(self, img: Image.Image, image_path: Path) -> EvaluationResult:
        """Gemini API를 호출하고 결과를 파싱합니다."""
        response = await self._client.aio.models.generate_content(
            model=self._settings.gemini_model,
            contents=[img, EVALUATION_PROMPT],
            config={
                "system_instruction": SYSTEM_PROMPT,
                "temperature": 0.1,
            },
        )
        logger.debug("Gemini 응답: %s", response.text)
        return _parse_response(response.text, image_path)
