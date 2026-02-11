"""평가 결과 데이터 모델."""

from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from pipeeye.utils.exif import ImageMetadata


class Verdict(str, Enum):
    """평가 판정 결과."""

    PASS = "PASS"
    FAIL = "FAIL"
    ERROR = "ERROR"


class EvaluationResult(BaseModel):
    """단일 이미지 평가 결과."""

    file_path: Path
    verdict: Verdict
    pipe_visible: bool = Field(description="배관이 명확히 보이는지 여부")
    environment_visible: bool = Field(description="주변 환경이 보이는지 여부")
    reasons: list[str] = Field(default_factory=list, description="판정 사유 목록")
    confidence: float = Field(default=0.0, ge=0.0, le=1.0, description="판정 신뢰도 (0~1)")
    error_message: str | None = Field(default=None, description="에러 발생 시 메시지")

    @staticmethod
    def make_error(file_path: Path, message: str) -> "EvaluationResult":
        """에러 결과를 생성합니다."""
        return EvaluationResult(
            file_path=file_path,
            verdict=Verdict.ERROR,
            pipe_visible=False,
            environment_visible=False,
            reasons=[],
            confidence=0.0,
            error_message=message,
        )


class SequenceResult(BaseModel):
    """사진 순서/방향 분석 결과."""

    model_config = {"arbitrary_types_allowed": True}

    ordered_images: list[Path] = Field(description="정렬된 이미지 경로")
    metadata: list = Field(default_factory=list, description="각 이미지의 EXIF 정보 (정렬 순서)")
    direction_description: str = Field(description="방향 설명 (예: 남→북)")
    method: str = Field(description="사용된 분석 방법 (gps, timestamp, visual)")
    confidence: float = Field(default=0.0, ge=0.0, le=1.0, description="분석 신뢰도 (0~1)")
