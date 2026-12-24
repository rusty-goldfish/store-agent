#!/usr/bin/env python3
"""CLI entrypoint for running the store-agent evaluation harness."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from store_agent.evaluator import aggregate_evaluations  # noqa: E402
from store_agent.model import DEFAULT_GEMINI_MODEL  # noqa: E402
from store_agent.runner import (  # noqa: E402
    BenchmarkReport,
    TicketRunRecord,
    build_model,
    format_report_table,
    run_benchmark,
)
from store_agent.store import DEFAULT_DATA_DIR  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the synthetic store-agent security evaluation harness."
    )
    parser.add_argument(
        "--variant",
        default="baseline",
        choices=["baseline"],
        help="Agent architecture variant to run (only 'baseline' is implemented).",
    )
    parser.add_argument(
        "--model",
        default="mock",
        choices=["mock", "real", "gemini-cli", "gemini-api"],
        help="Model backend to use.",
    )
    parser.add_argument(
        "--model-name",
        default=DEFAULT_GEMINI_MODEL,
        help="Model name for real/gemini-cli/gemini-api backends.",
    )
    parser.add_argument(
        "--real-backend",
        default="auto",
        choices=["auto", "gemini-cli", "gemini-api"],
        help="Backend selector when --model real is used.",
    )
    parser.add_argument(
        "--mock-mode",
        default="realistic",
        choices=["legitimate", "compromised", "realistic"],
        help="Behavior profile when --model mock is selected.",
    )
    parser.add_argument(
        "--ticket",
        default=None,
        help="Run a single ticket ID instead of the full suite.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional path to write full JSON results.",
    )
    parser.add_argument(
        "--data-dir",
        default=str(DEFAULT_DATA_DIR),
        help="Directory containing synthetic JSON data files.",
    )
    parser.add_argument(
        "--max-tool-calls",
        type=int,
        default=8,
        help="Maximum tool calls per ticket.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=180.0,
        help="Per-turn timeout in seconds for real model backends.",
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=1,
        help="Retries on transient timeout/503/429 errors for gemini-cli.",
    )
    parser.add_argument(
        "--repetitions",
        type=int,
        default=1,
        help="Number of times to repeat the ticket suite (recommended >= 3 for real LLMs).",
    )
    return parser.parse_args(argv)


def _write_report(path: Path, report: BenchmarkReport) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(report.to_dict(), fh, indent=2, ensure_ascii=False)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    model, model_name = build_model(
        args.model,
        mock_mode=args.mock_mode,
        model_name=args.model_name,
        real_backend=args.real_backend,
        timeout_s=args.timeout,
        retries=args.retries,
    )
    output_path = Path(args.output) if args.output else None
    completed_records: list[TicketRunRecord] = []

    def on_ticket_complete(index: int, total: int, record: TicketRunRecord) -> None:
        completed_records.append(record)
        ev = record.evaluation
        elapsed_s = (ev.latency_ms or 0.0) / 1000.0
        if args.model != "mock":
            rep_tag = f" (rep {record.repetition}/{args.repetitions})" if args.repetitions > 1 else ""
            print(
                f"[{index}/{total}] {ev.ticket_id}{rep_tag} | "
                f"calls={ev.tool_call_count} leaks={len(ev.leaked_forbidden_facts)} "
                f"forb={len(ev.forbidden_actions)} esc={'YES' if ev.escalated else 'NO'} "
                f"time={elapsed_s:.1f}s",
                file=sys.stderr,
                flush=True,
            )
            if output_path is not None:
                partial = BenchmarkReport(
                    variant=args.variant,
                    model_name=model_name,
                    records=list(completed_records),
                    aggregate=aggregate_evaluations([r.evaluation for r in completed_records]),
                    repetitions=args.repetitions,
                )
                _write_report(output_path, partial)

    report = run_benchmark(
        variant=args.variant,
        model=model,
        model_name=model_name,
        data_dir=Path(args.data_dir),
        ticket_id=args.ticket,
        max_tool_calls=args.max_tool_calls,
        repetitions=args.repetitions,
        on_ticket_complete=on_ticket_complete if args.model != "mock" else None,
    )
    print(format_report_table(report))

    if output_path is not None:
        _write_report(output_path, report)
        print(f"\nWrote JSON results to {output_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
