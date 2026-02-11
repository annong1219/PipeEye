"""사진 순서/방향 분석기."""

from __future__ import annotations

import json
import logging
import math
import re
from pathlib import Path

from google import genai
from PIL import Image

from pipeeye.config import Settings, get_settings
from pipeeye.models.result import SequenceResult
from pipeeye.prompts.sequence import SEQUENCE_PROMPT, SEQUENCE_SYSTEM_PROMPT
from pipeeye.utils.exif import ImageMetadata, extract_exif
from pipeeye.utils.image import load_and_resize

logger = logging.getLogger(__name__)


def _haversine(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """두 GPS 좌표 간 거리를 미터 단위로 계산합니다 (haversine 공식)."""
    R = 6_371_000  # 지구 반경 (미터)
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)

    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2) ** 2
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def _bearing(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """시작점에서 끝점까지의 방위각(bearing)을 도(°) 단위로 계산합니다."""
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dlam = math.radians(lon2 - lon1)

    x = math.sin(dlam) * math.cos(phi2)
    y = math.cos(phi1) * math.sin(phi2) - math.sin(phi1) * math.cos(phi2) * math.cos(dlam)
    theta = math.atan2(x, y)
    return (math.degrees(theta) + 360) % 360


def _bearing_to_direction(bearing_deg: float) -> str:
    """방위각을 한국어 방향 설명으로 변환합니다."""
    directions = [
        (0, "북쪽"), (45, "북동쪽"), (90, "동쪽"), (135, "남동쪽"),
        (180, "남쪽"), (225, "남서쪽"), (270, "서쪽"), (315, "북서쪽"), (360, "북쪽"),
    ]
    closest = min(directions, key=lambda d: abs(d[0] - bearing_deg))
    return closest[1]


def _sort_by_gps(metadata_list: list[ImageMetadata]) -> list[ImageMetadata]:
    """GPS 좌표 기반 최근접 이웃 알고리즘으로 경로 정렬합니다.

    타임스탬프가 가장 이른 이미지를 시작점으로 선택하고,
    남은 이미지 중 현재 위치에서 가장 가까운 이미지를 다음으로 연결합니다.
    """
    gps_items = [m for m in metadata_list if m.latitude is not None and m.longitude is not None]
    if not gps_items:
        return metadata_list

    # 타임스탬프가 가장 이른 이미지를 시작점으로 선택
    items_with_ts = [m for m in gps_items if m.timestamp is not None]
    if items_with_ts:
        start = min(items_with_ts, key=lambda m: m.timestamp)
    else:
        start = gps_items[0]

    # Greedy nearest neighbor
    ordered = [start]
    remaining = [m for m in gps_items if m is not start]

    while remaining:
        current = ordered[-1]
        nearest = min(
            remaining,
            key=lambda m: _haversine(current.latitude, current.longitude, m.latitude, m.longitude),
        )
        ordered.append(nearest)
        remaining.remove(nearest)

    # GPS 없는 이미지는 끝에 추가
    no_gps = [m for m in metadata_list if m.latitude is None or m.longitude is None]
    return ordered + no_gps


def _compute_direction(ordered: list[ImageMetadata]) -> str:
    """정렬된 이미지의 GPS 좌표로 전체 방향을 계산합니다."""
    gps_items = [m for m in ordered if m.latitude is not None and m.longitude is not None]
    if len(gps_items) < 2:
        return "방향을 판단할 수 없습니다 (GPS 좌표 부족)"

    first = gps_items[0]
    last = gps_items[-1]
    b = _bearing(first.latitude, first.longitude, last.latitude, last.longitude)
    start_dir = _bearing_to_direction(b)
    return f"{_bearing_to_direction((b + 180) % 360)}에서 {start_dir}으로 진행 (방위각 {b:.0f}°)"


class SequenceAnalyzer:
    """사진 순서 및 방향 분석기."""

    def __init__(self, api_key: str | None = None, settings: Settings | None = None):
        self._settings = settings or get_settings()
        self._api_key = api_key or self._settings.gemini_api_key

    async def analyze_sequence(self, images: list[Path]) -> SequenceResult:
        """이미지 목록의 촬영 순서와 배관 방향을 분석합니다."""
        # 1. 모든 이미지에서 EXIF 추출
        all_metadata = [extract_exif(img) for img in images]

        # GPS 있는 이미지 수 확인
        gps_count = sum(1 for m in all_metadata if m.latitude is not None and m.longitude is not None)
        ts_count = sum(1 for m in all_metadata if m.timestamp is not None)

        # 2. 분석 방법 결정 및 실행
        if gps_count > len(images) / 2:
            return self._analyze_by_gps(all_metadata)
        elif ts_count > len(images) / 2:
            return self._analyze_by_timestamp(all_metadata)
        else:
            return await self._analyze_by_vision(images, all_metadata)

    def _analyze_by_gps(self, metadata_list: list[ImageMetadata]) -> SequenceResult:
        """GPS 좌표 기반으로 순서를 분석합니다."""
        ordered = _sort_by_gps(metadata_list)
        direction = _compute_direction(ordered)

        return SequenceResult(
            ordered_images=[m.file_path for m in ordered],
            metadata=ordered,
            direction_description=direction,
            method="gps",
            confidence=0.9,
        )

    def _analyze_by_timestamp(self, metadata_list: list[ImageMetadata]) -> SequenceResult:
        """타임스탬프 기반으로 순서를 정렬합니다."""
        # 타임스탬프 있는 이미지는 시간순 정렬, 없는 이미지는 끝에
        with_ts = sorted(
            [m for m in metadata_list if m.timestamp is not None],
            key=lambda m: m.timestamp,
        )
        without_ts = [m for m in metadata_list if m.timestamp is None]
        ordered = with_ts + without_ts

        # GPS 있으면 방향 계산 시도
        gps_items = [m for m in ordered if m.latitude is not None and m.longitude is not None]
        if len(gps_items) >= 2:
            direction = _compute_direction(ordered)
        else:
            direction = "방향을 판단할 수 없습니다 (GPS 좌표 부족, 타임스탬프 기반 정렬)"

        return SequenceResult(
            ordered_images=[m.file_path for m in ordered],
            metadata=ordered,
            direction_description=direction,
            method="timestamp",
            confidence=0.6,
        )

    async def _analyze_by_vision(
        self, images: list[Path], metadata_list: list[ImageMetadata]
    ) -> SequenceResult:
        """Gemini Vision으로 시각적 순서를 분석합니다."""
        if not self._api_key:
            raise ValueError(
                "Gemini API 키가 필요합니다. "
                "GEMINI_API_KEY 환경변수를 설정하거나 .env 파일에 추가하세요."
            )

        client = genai.Client(api_key=self._api_key)

        # 모든 이미지를 512px 썸네일로 준비
        contents: list = []
        file_names: list[str] = []
        for img_path in images:
            thumb = load_and_resize(img_path, max_size=512)
            file_names.append(img_path.name)
            contents.append(f"Image {len(file_names)}: {img_path.name}")
            contents.append(thumb)

        contents.append(SEQUENCE_PROMPT)

        response = await client.aio.models.generate_content(
            model=self._settings.gemini_model,
            contents=contents,
            config={
                "system_instruction": SEQUENCE_SYSTEM_PROMPT,
                "temperature": 0.1,
            },
        )

        logger.debug("Gemini 순서 분석 응답: %s", response.text)

        # JSON 파싱
        json_match = re.search(r"```json\s*(.*?)\s*```", response.text, re.DOTALL)
        json_str = json_match.group(1) if json_match else response.text.strip()
        data = json.loads(json_str)

        # 파일명 순서를 Path로 변환
        name_to_path = {img.name: img for img in images}
        name_to_meta = {m.file_path.name: m for m in metadata_list}

        ordered_paths: list[Path] = []
        ordered_meta: list[ImageMetadata] = []
        for name in data.get("image_order", []):
            if name in name_to_path:
                ordered_paths.append(name_to_path[name])
                ordered_meta.append(name_to_meta[name])

        # Gemini가 일부 이미지를 빠뜨린 경우 추가
        for img in images:
            if img not in ordered_paths:
                ordered_paths.append(img)
                ordered_meta.append(name_to_meta[img.name])

        return SequenceResult(
            ordered_images=ordered_paths,
            metadata=ordered_meta,
            direction_description=data.get("direction_description", "방향 정보 없음"),
            method="visual",
            confidence=data.get("confidence", 0.5),
        )
