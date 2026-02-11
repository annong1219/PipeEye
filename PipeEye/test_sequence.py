"""샘플 이미지로 PipeEye 순서/방향 분석 테스트."""

import asyncio
import io
import sys
from pathlib import Path

from pipeeye.analyzers.sequence import SequenceAnalyzer
from pipeeye.config import get_settings
from pipeeye.utils.exif import extract_exif
from pipeeye.utils.image import collect_images

# Windows 터미널 한글 출력 지원
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

METHOD_LABEL = {"gps": "GPS 좌표", "timestamp": "타임스탬프", "visual": "Gemini 시각 분석"}


async def main():
    settings = get_settings()

    # 프로젝트 루트의 샘플 이미지 수집
    project_root = Path("testjpg")
    images = collect_images(project_root)

    print(f"=== PipeEye 순서 분석 테스트 ({len(images)}개 이미지) ===")
    print(f"모델: {settings.gemini_model}")
    print()

    # 1. EXIF 메타데이터 확인
    print("--- EXIF 메타데이터 ---")
    for img in images:
        meta = extract_exif(img)
        ts = meta.timestamp.strftime("%Y-%m-%d %H:%M:%S") if meta.timestamp else "없음"
        lat = f"{meta.latitude:.6f}" if meta.latitude is not None else "없음"
        lon = f"{meta.longitude:.6f}" if meta.longitude is not None else "없음"
        compass = f"{meta.compass_direction:.1f}°" if meta.compass_direction is not None else "없음"
        print(f"  {img.name}: 시간={ts}, 위도={lat}, 경도={lon}, 나침반={compass}")
    print()

    # 2. 순서 분석 실행
    print("순서 분석 시작...", flush=True)
    analyzer = SequenceAnalyzer(settings=settings)
    result = await analyzer.analyze_sequence(images)

    # 3. 결과 출력
    print()
    print("--- 분석 결과 ---")
    print(f"  분석 방법: {METHOD_LABEL.get(result.method, result.method)}")
    print(f"  신뢰도: {result.confidence:.0%}")
    print(f"  배관 방향: {result.direction_description}")
    print()

    print("--- 추정 촬영 순서 ---")
    for i, img_path in enumerate(result.ordered_images, 1):
        print(f"  {i}. {img_path.name}")
    print()


if __name__ == "__main__":
    asyncio.run(main())
