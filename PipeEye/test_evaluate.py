"""샘플 이미지 4장으로 PipeEye 평가 테스트."""

import asyncio
import sys
import io
from pathlib import Path

from pipeeye.analyzers.gemini import GeminiAnalyzer
from pipeeye.analyzers.hybrid import HybridAnalyzer
from pipeeye.analyzers.opencv_prefilter import OpenCVPrefilter
from pipeeye.config import get_settings
from pipeeye.utils.image import collect_images

# Windows 터미널 한글 출력 지원
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")


async def main():
    settings = get_settings()
    prefilter = OpenCVPrefilter(settings=settings)
    gemini = GeminiAnalyzer(settings=settings)
    analyzer = HybridAnalyzer(prefilter=prefilter, llm_analyzer=gemini)

    # 프로젝트 루트의 샘플 이미지 수집
    project_root = Path("testjpg")
    images = collect_images(project_root)

    print(f"=== PipeEye 테스트 ({len(images)}개 이미지) ===")
    print(f"모델: {settings.gemini_model}")
    print()

    # 모든 이미지를 동시에 분석
    print(f"동시 분석 시작...", flush=True)
    results = await asyncio.gather(*(analyzer.analyze(img_path) for img_path in images))

    verdict_mark = {"PASS": "[PASS]", "FAIL": "[FAIL]", "ERROR": "[ERROR]"}
    for img_path, result in zip(images, results):
        status = verdict_mark.get(result.verdict.value, result.verdict.value)

        print(f"{img_path.name}:")
        print(f"  결과: {status}")
        print(f"  배관 보임: {'예' if result.pipe_visible else '아니오'}")
        print(f"  환경 보임: {'예' if result.environment_visible else '아니오'}")
        print(f"  신뢰도: {result.confidence:.0%}")
        if result.reasons:
            print(f"  사유:")
            for reason in result.reasons:
                print(f"    - {reason}")
        if result.error_message:
            print(f"  오류: {result.error_message}")
        print()


if __name__ == "__main__":
    asyncio.run(main())
