"""하이브리드 분석 파이프라인: OpenCV 사전필터 + LLM 분석기."""

import logging
from pathlib import Path

from pipeeye.analyzers.base import ImageAnalyzer
from pipeeye.analyzers.opencv_prefilter import OpenCVPrefilter
from pipeeye.models.result import EvaluationResult

logger = logging.getLogger(__name__)


class HybridAnalyzer(ImageAnalyzer):
    """OpenCV 사전필터 + LLM 분석기 조합 파이프라인.

    1단계: OpenCV로 명백히 불량인 사진 차단
    2단계: LLM으로 배관/환경 가시성 의미론적 판단
    """

    def __init__(self, prefilter: OpenCVPrefilter, llm_analyzer: ImageAnalyzer):
        self._prefilter = prefilter
        self._llm_analyzer = llm_analyzer

    async def analyze(self, image_path: Path) -> EvaluationResult:
        """하이브리드 파이프라인으로 이미지를 분석합니다."""
        # 1단계: OpenCV 사전필터
        prefilter_result = self._prefilter.check(image_path)
        if not prefilter_result.passed:
            logger.info("사전필터 불합격: %s", image_path.name)
            return self._prefilter.to_fail_result(image_path, prefilter_result)

        # 2단계: LLM 분석
        logger.info("LLM 분석 시작: %s", image_path.name)
        return await self._llm_analyzer.analyze(image_path)
