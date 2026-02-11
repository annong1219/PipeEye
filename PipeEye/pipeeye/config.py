"""환경변수 및 .env 설정 관리."""

from pathlib import Path

from dotenv import load_dotenv
from pydantic import Field
from pydantic_settings import BaseSettings

load_dotenv()


class Settings(BaseSettings):
    """애플리케이션 설정."""

    gemini_api_key: str = Field(default="AIzaSyAT6NEBQwYVeihdfTGX7QSuT7KzbB37qNw", alias="GEMINI_API_KEY")
    gemini_model: str = Field(default="gemini-2.5-flash", alias="GEMINI_MODEL")

    # OpenCV 사전필터 기준값
    min_width: int = 640
    min_height: int = 480
    blur_threshold: float = 100.0
    brightness_min: float = 40.0
    brightness_max: float = 240.0
    contrast_min: float = 30.0

    # 이미지 리사이즈 (API 전송용)
    max_image_size: int = 1024

    model_config = {"env_prefix": "PIPEEYE_", "extra": "ignore"}


def get_settings() -> Settings:
    """설정 인스턴스를 반환합니다."""
    return Settings()
