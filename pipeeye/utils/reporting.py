"""결과 출력 유틸리티 (JSON/CSV)."""

import csv
import json
from pathlib import Path

from pipeeye.models.result import EvaluationResult


def results_to_dicts(results: list[EvaluationResult]) -> list[dict]:
    """결과 목록을 직렬화 가능한 딕셔너리 리스트로 변환합니다."""
    rows = []
    for r in results:
        rows.append({
            "file": str(r.file_path),
            "verdict": r.verdict.value,
            "pipe_visible": r.pipe_visible,
            "environment_visible": r.environment_visible,
            "reasons": "; ".join(r.reasons),
            "confidence": r.confidence,
            "error": r.error_message or "",
        })
    return rows


def save_json(results: list[EvaluationResult], output_path: Path) -> None:
    """결과를 JSON 파일로 저장합니다."""
    data = results_to_dicts(results)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def save_csv(results: list[EvaluationResult], output_path: Path) -> None:
    """결과를 CSV 파일로 저장합니다."""
    data = results_to_dicts(results)
    if not data:
        return
    fieldnames = list(data[0].keys())
    with open(output_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(data)


def save_results(results: list[EvaluationResult], output_path: Path) -> None:
    """파일 확장자에 따라 JSON 또는 CSV로 저장합니다."""
    ext = output_path.suffix.lower()
    if ext == ".csv":
        save_csv(results, output_path)
    else:
        save_json(results, output_path)
