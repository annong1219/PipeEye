"""분석기 추상 베이스 클래스."""

from abc import ABC, abstractmethod
from pathlib import Path

from pipeeye.models.result import EvaluationResult


class ImageAnalyzer(ABC):
    """이미지 분석기 인터페이스.

    모든 분석기는 이 클래스를 상속하여 analyze 메서드를 구현합니다.
    """

    @abstractmethod
    async def analyze(self, image_path: Path) -> EvaluationResult:
        """이미지를 분석하여 평가 결과를 반환합니다."""
        ...
