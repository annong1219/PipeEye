"""이미지 로딩, 리사이즈, 인코딩 유틸리티."""

import base64
import io
from pathlib import Path

from PIL import Image

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def is_image_file(path: Path) -> bool:
    """이미지 파일 여부를 확인합니다."""
    return path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS


def load_and_resize(path: Path, max_size: int = 1024) -> Image.Image:
    """이미지를 로드하고 max_size 이내로 리사이즈합니다."""
    img = Image.open(path)
    img = img.convert("RGB")
    if max(img.size) > max_size:
        img.thumbnail((max_size, max_size), Image.LANCZOS)
    return img


def image_to_base64(img: Image.Image, format: str = "JPEG") -> str:
    """PIL 이미지를 base64 문자열로 인코딩합니다."""
    buffer = io.BytesIO()
    img.save(buffer, format=format, quality=85)
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def image_to_bytes(img: Image.Image, format: str = "JPEG") -> bytes:
    """PIL 이미지를 바이트로 변환합니다."""
    buffer = io.BytesIO()
    img.save(buffer, format=format, quality=85)
    return buffer.getvalue()


def collect_images(path: Path) -> list[Path]:
    """경로에서 이미지 파일 목록을 수집합니다.

    파일이면 해당 파일만, 디렉토리면 내부 이미지 파일 목록을 반환합니다.
    """
    if path.is_file():
        if is_image_file(path):
            return [path]
        return []
    if path.is_dir():
        return sorted(p for p in path.iterdir() if is_image_file(p))
    return []
