"""OpenCV 기반 이미지 품질 사전필터."""

import logging
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from pipeeye.config import Settings, get_settings
from pipeeye.models.result import EvaluationResult, Verdict

logger = logging.getLogger(__name__)


@dataclass
class PrefilterResult:
    """사전필터 결과."""

    passed: bool
    reasons: list[str] = field(default_factory=list)


class OpenCVPrefilter:
    """OpenCV 기반 이미지 품질 사전필터.

    명백히 불량인 사진을 사전에 차단합니다:
    - 해상도가 너무 낮은 사진
    - 흐린 사진
    - 너무 어둡거나 밝은 사진
    - 대비가 너무 낮은 사진
    """

    def __init__(self, settings: Settings | None = None):
        self._settings = settings or get_settings()

    def check(self, image_path: Path) -> PrefilterResult:
        """이미지 품질을 검사합니다."""
        # OpenCV imread는 non-ASCII 경로를 지원하지 않으므로 numpy로 읽기
        buf = np.fromfile(str(image_path), dtype=np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if img is None:
            return PrefilterResult(passed=False, reasons=["이미지를 읽을 수 없습니다"])

        reasons: list[str] = []

        # 해상도 검사
        h, w = img.shape[:2]
        if w < self._settings.min_width or h < self._settings.min_height:
            reasons.append(
                f"해상도 부족: {w}x{h} (최소 {self._settings.min_width}x{self._settings.min_height})"
            )

        # 그레이스케일 변환
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # 흐림 검사 (Laplacian 분산)
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        if laplacian_var < self._settings.blur_threshold:
            reasons.append(f"이미지가 흐립니다 (선명도: {laplacian_var:.1f}, 기준: {self._settings.blur_threshold})")

        # 밝기 검사
        mean_brightness = float(np.mean(gray))
        if mean_brightness < self._settings.brightness_min:
            reasons.append(f"이미지가 너무 어둡습니다 (밝기: {mean_brightness:.1f})")
        elif mean_brightness > self._settings.brightness_max:
            reasons.append(f"이미지가 너무 밝습니다 (밝기: {mean_brightness:.1f})")

        # 대비 검사
        contrast = float(np.std(gray))
        if contrast < self._settings.contrast_min:
            reasons.append(f"대비가 너무 낮습니다 (대비: {contrast:.1f}, 기준: {self._settings.contrast_min})")

        passed = len(reasons) == 0
        if not passed:
            logger.info("사전필터 불합격 (%s): %s", image_path.name, reasons)

        return PrefilterResult(passed=passed, reasons=reasons)

    def to_fail_result(self, image_path: Path, prefilter_result: PrefilterResult) -> EvaluationResult:
        """사전필터 불합격 결과를 EvaluationResult로 변환합니다."""
        return EvaluationResult(
            file_path=image_path,
            verdict=Verdict.FAIL,
            pipe_visible=False,
            environment_visible=False,
            reasons=[f"[사전필터] {r}" for r in prefilter_result.reasons],
            confidence=1.0,
        )
