"""Typer CLI 인터페이스."""

import asyncio
import logging
from pathlib import Path
from typing import Annotated, Optional

import typer
from rich.console import Console
from rich.table import Table

from pipeeye.analyzers.gemini import GeminiAnalyzer
from pipeeye.analyzers.hybrid import HybridAnalyzer
from pipeeye.analyzers.opencv_prefilter import OpenCVPrefilter
from pipeeye.analyzers.sequence import SequenceAnalyzer
from pipeeye.config import get_settings
from pipeeye.models.result import EvaluationResult, SequenceResult, Verdict
from pipeeye.utils.exif import ImageMetadata
from pipeeye.utils.image import collect_images
from pipeeye.utils.reporting import save_results

app = typer.Typer(
    name="pipeeye",
    help="배관 공사 성과심사 사진 평가 프로그램",
    no_args_is_help=True,
)
console = Console()

VERDICT_STYLE = {
    Verdict.PASS: "[bold green]PASS[/bold green]",
    Verdict.FAIL: "[bold red]FAIL[/bold red]",
    Verdict.ERROR: "[bold yellow]ERROR[/bold yellow]",
}


def _print_result(result: EvaluationResult) -> None:
    """단일 결과를 콘솔에 출력합니다."""
    style = VERDICT_STYLE[result.verdict]
    console.print(f"  {result.file_path.name}: {style}")
    if result.reasons:
        for reason in result.reasons:
            console.print(f"    - {reason}")
    if result.error_message:
        console.print(f"    [yellow]오류: {result.error_message}[/yellow]")


def _print_summary_table(results: list[EvaluationResult]) -> None:
    """결과 요약 테이블을 출력합니다."""
    table = Table(title="평가 결과 요약")
    table.add_column("파일", style="cyan")
    table.add_column("판정", justify="center")
    table.add_column("배관", justify="center")
    table.add_column("환경", justify="center")
    table.add_column("신뢰도", justify="center")
    table.add_column("사유")

    for r in results:
        verdict_str = {"PASS": "[green]PASS[/green]", "FAIL": "[red]FAIL[/red]", "ERROR": "[yellow]ERROR[/yellow]"}[
            r.verdict.value
        ]
        pipe = "[green]O[/green]" if r.pipe_visible else "[red]X[/red]"
        env = "[green]O[/green]" if r.environment_visible else "[red]X[/red]"
        confidence = f"{r.confidence:.0%}"
        reasons = "; ".join(r.reasons[:2]) if r.reasons else (r.error_message or "")
        table.add_row(r.file_path.name, verdict_str, pipe, env, confidence, reasons)

    console.print()
    console.print(table)

    pass_count = sum(1 for r in results if r.verdict == Verdict.PASS)
    fail_count = sum(1 for r in results if r.verdict == Verdict.FAIL)
    error_count = sum(1 for r in results if r.verdict == Verdict.ERROR)
    console.print(
        f"\n합격: [green]{pass_count}[/green] / "
        f"불합격: [red]{fail_count}[/red] / "
        f"오류: [yellow]{error_count}[/yellow] / "
        f"전체: {len(results)}"
    )


async def _analyze_images(images: list[Path], api_key: str | None) -> list[EvaluationResult]:
    """이미지 목록을 분석합니다."""
    settings = get_settings()
    gemini = GeminiAnalyzer(api_key=api_key, settings=settings)
    prefilter = OpenCVPrefilter(settings=settings)
    analyzer = HybridAnalyzer(prefilter=prefilter, llm_analyzer=gemini)

    console.print(f"동시 분석 시작 ({len(images)}개)...\n")
    results = list(await asyncio.gather(*(analyzer.analyze(img_path) for img_path in images)))

    for i, result in enumerate(results, 1):
        style = VERDICT_STYLE[result.verdict]
        console.print(f"[{i}/{len(images)}] {result.file_path.name}: {style}")
        if result.reasons:
            for reason in result.reasons:
                console.print(f"    - {reason}")
        if result.error_message:
            console.print(f"    [yellow]오류: {result.error_message}[/yellow]")

    return results


@app.command()
def analyze(
    path: Annotated[Path, typer.Argument(help="이미지 파일 또는 폴더 경로")],
    output: Annotated[Optional[Path], typer.Option("--output", "-o", help="결과 저장 경로 (.json 또는 .csv)")] = None,
    api_key: Annotated[Optional[str], typer.Option("--api-key", "-k", help="Gemini API 키")] = None,
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="상세 로그 출력")] = False,
) -> None:
    """이미지를 분석하여 성과심사 기준 적합 여부를 판정합니다."""
    if verbose:
        logging.basicConfig(level=logging.DEBUG, format="%(levelname)s: %(message)s")
    else:
        logging.basicConfig(level=logging.WARNING)

    resolved = path.resolve()
    images = collect_images(resolved)

    if not images:
        console.print(f"[red]이미지를 찾을 수 없습니다: {path}[/red]")
        raise typer.Exit(1)

    console.print(f"[bold]PipeEye 배관 사진 평가[/bold] - {len(images)}개 이미지\n")

    try:
        results = asyncio.run(_analyze_images(images, api_key))
    except ValueError as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(1)

    _print_summary_table(results)

    if output:
        save_results(results, output)
        console.print(f"\n결과 저장: {output}")


METHOD_LABEL = {
    "gps": "[green]GPS 좌표[/green]",
    "timestamp": "[yellow]타임스탬프[/yellow]",
    "visual": "[cyan]Gemini 시각 분석[/cyan]",
}


def _print_metadata_table(metadata_list: list[ImageMetadata]) -> None:
    """EXIF 메타데이터 테이블을 출력합니다."""
    table = Table(title="EXIF 메타데이터")
    table.add_column("파일", style="cyan")
    table.add_column("촬영 시간", justify="center")
    table.add_column("위도", justify="right")
    table.add_column("경도", justify="right")
    table.add_column("나침반", justify="right")

    for m in metadata_list:
        ts = m.timestamp.strftime("%Y-%m-%d %H:%M:%S") if m.timestamp else "-"
        lat = f"{m.latitude:.6f}" if m.latitude is not None else "-"
        lon = f"{m.longitude:.6f}" if m.longitude is not None else "-"
        compass = f"{m.compass_direction:.1f}°" if m.compass_direction is not None else "-"
        table.add_row(m.file_path.name, ts, lat, lon, compass)

    console.print()
    console.print(table)


def _print_sequence_result(result: SequenceResult) -> None:
    """순서 분석 결과를 출력합니다."""
    # 정렬 결과 테이블
    table = Table(title="추정 촬영 순서")
    table.add_column("순서", justify="center", style="bold")
    table.add_column("파일", style="cyan")

    for i, img_path in enumerate(result.ordered_images, 1):
        table.add_row(str(i), img_path.name)

    console.print()
    console.print(table)

    # 방향 및 방법
    console.print(f"\n[bold]배관 방향:[/bold] {result.direction_description}")
    method_label = METHOD_LABEL.get(result.method, result.method)
    console.print(f"[bold]분석 방법:[/bold] {method_label}")
    console.print(f"[bold]신뢰도:[/bold] {result.confidence:.0%}")


@app.command()
def sequence(
    path: Annotated[Path, typer.Argument(help="이미지 파일 또는 폴더 경로")],
    output: Annotated[Optional[Path], typer.Option("--output", "-o", help="결과 저장 경로 (.json)")] = None,
    api_key: Annotated[Optional[str], typer.Option("--api-key", "-k", help="Gemini API 키")] = None,
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="상세 로그 출력")] = False,
) -> None:
    """사진의 촬영 순서와 배관 경로 방향을 분석합니다."""
    if verbose:
        logging.basicConfig(level=logging.DEBUG, format="%(levelname)s: %(message)s")
    else:
        logging.basicConfig(level=logging.WARNING)

    resolved = path.resolve()
    images = collect_images(resolved)

    if not images:
        console.print(f"[red]이미지를 찾을 수 없습니다: {path}[/red]")
        raise typer.Exit(1)

    if len(images) < 2:
        console.print("[red]순서 분석에는 최소 2장의 이미지가 필요합니다.[/red]")
        raise typer.Exit(1)

    console.print(f"[bold]PipeEye 사진 순서 분석[/bold] - {len(images)}개 이미지\n")

    try:
        analyzer = SequenceAnalyzer(api_key=api_key)
        result = asyncio.run(analyzer.analyze_sequence(images))
    except ValueError as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(1)
    except Exception as e:
        console.print(f"[red]분석 중 오류 발생: {e}[/red]")
        raise typer.Exit(1)

    # EXIF 메타데이터 테이블 출력
    _print_metadata_table(result.metadata)

    # 순서 분석 결과 출력
    _print_sequence_result(result)

    if output:
        import json as json_module

        data = {
            "ordered_images": [str(p) for p in result.ordered_images],
            "direction_description": result.direction_description,
            "method": result.method,
            "confidence": result.confidence,
            "metadata": [
                {
                    "file": str(m.file_path),
                    "timestamp": m.timestamp.isoformat() if m.timestamp else None,
                    "latitude": m.latitude,
                    "longitude": m.longitude,
                    "compass_direction": m.compass_direction,
                }
                for m in result.metadata
            ],
        }
        with open(output, "w", encoding="utf-8") as f:
            json_module.dump(data, f, ensure_ascii=False, indent=2)
        console.print(f"\n결과 저장: {output}")
