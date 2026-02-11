"""EXIF 메타데이터 추출 유틸리티."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from PIL import Image
from PIL.ExifTags import GPSTAGS, TAGS

logger = logging.getLogger(__name__)


@dataclass
class ImageMetadata:
    """이미지 EXIF 메타데이터."""

    file_path: Path
    timestamp: datetime | None = None
    latitude: float | None = None
    longitude: float | None = None
    compass_direction: float | None = None


def _dms_to_dd(dms: tuple, ref: str) -> float:
    """GPS 좌표를 DMS(도/분/초)에서 DD(십진도)로 변환합니다."""
    degrees = float(dms[0])
    minutes = float(dms[1])
    seconds = float(dms[2])
    dd = degrees + minutes / 60 + seconds / 3600
    if ref in ("S", "W"):
        dd = -dd
    return dd


def _extract_gps_info(gps_data: dict) -> tuple[float | None, float | None, float | None]:
    """GPS EXIF 데이터에서 위도, 경도, 나침반 방향을 추출합니다."""
    # GPS 태그 이름으로 변환
    gps_info = {}
    for tag_id, value in gps_data.items():
        tag_name = GPSTAGS.get(tag_id, tag_id)
        gps_info[tag_name] = value

    latitude = None
    longitude = None
    compass = None

    if "GPSLatitude" in gps_info and "GPSLatitudeRef" in gps_info:
        latitude = _dms_to_dd(gps_info["GPSLatitude"], gps_info["GPSLatitudeRef"])

    if "GPSLongitude" in gps_info and "GPSLongitudeRef" in gps_info:
        longitude = _dms_to_dd(gps_info["GPSLongitude"], gps_info["GPSLongitudeRef"])

    if "GPSImgDirection" in gps_info:
        compass = float(gps_info["GPSImgDirection"])

    return latitude, longitude, compass


def extract_exif(path: Path) -> ImageMetadata:
    """이미지 파일에서 EXIF 메타데이터를 추출합니다.

    EXIF가 없는 경우 모든 필드가 None인 ImageMetadata를 반환합니다.
    """
    metadata = ImageMetadata(file_path=path)

    try:
        img = Image.open(path)
        exif_data = img._getexif()
        if exif_data is None:
            return metadata

        # 태그 이름으로 변환
        exif = {}
        for tag_id, value in exif_data.items():
            tag_name = TAGS.get(tag_id, tag_id)
            exif[tag_name] = value

        # 타임스탬프 추출
        for ts_tag in ("DateTimeOriginal", "DateTimeDigitized", "DateTime"):
            if ts_tag in exif:
                try:
                    metadata.timestamp = datetime.strptime(
                        str(exif[ts_tag]), "%Y:%m:%d %H:%M:%S"
                    )
                    break
                except ValueError:
                    continue

        # GPS 정보 추출
        if "GPSInfo" in exif:
            lat, lon, compass = _extract_gps_info(exif["GPSInfo"])
            metadata.latitude = lat
            metadata.longitude = lon
            metadata.compass_direction = compass

    except Exception as e:
        logger.debug("EXIF 추출 실패 (%s): %s", path.name, e)

    return metadata
