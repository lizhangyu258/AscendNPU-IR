#!/usr/bin/env python3
"""Compare repeated OJ JSON results and enforce the rank acceptance gate.

The OJ result may be a JSON object, a JSON string containing that object, or a
line of surrounding log text that contains the object. No third-party Python
packages are required.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
from pathlib import Path
from typing import Any, Iterable, Sequence


def _decode_json(value: Any) -> Any:
    while isinstance(value, str):
        value = json.loads(value)
    return value


def load_result(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8-sig").strip()
    try:
        value = _decode_json(json.loads(text))
    except json.JSONDecodeError:
        decoder = json.JSONDecoder()
        value = None
        for offset, char in enumerate(text):
            if char != "{":
                continue
            try:
                value, _ = decoder.raw_decode(text[offset:])
                value = _decode_json(value)
                break
            except json.JSONDecodeError:
                continue
        if value is None:
            raise ValueError(f"no JSON object found in {path}")

    if not isinstance(value, dict):
        raise ValueError(f"top-level result in {path} is not an object")
    detail = value.get("detail")
    if detail is not None:
        value["detail"] = _decode_json(detail)
    return value


def rank_of(result: dict[str, Any]) -> float:
    rank = result.get("rank")
    if isinstance(rank, dict):
        rank = rank.get("rank")
    if rank is None and isinstance(result.get("detail"), dict):
        rank = result["detail"].get("final_score")
    if rank is None:
        raise ValueError("result has neither rank.rank nor detail.final_score")
    return float(rank)


def details_by_case(result: dict[str, Any]) -> dict[str, dict[str, Any]]:
    detail = result.get("detail")
    if not isinstance(detail, dict):
        return {}
    return {
        str(item["testcase"]): item
        for item in detail.get("testcase_details", [])
        if isinstance(item, dict) and "testcase" in item
    }


def median(values: Sequence[float]) -> float:
    return float(statistics.median(values))


def mad(values: Sequence[float]) -> float:
    center = median(values)
    return median([abs(value - center) for value in values])


def percentile(sorted_values: Sequence[float], quantile: float) -> float:
    if not sorted_values:
        return math.nan
    position = quantile * (len(sorted_values) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return sorted_values[lower]
    fraction = position - lower
    return sorted_values[lower] * (1.0 - fraction) + sorted_values[upper] * fraction


def bootstrap_median_delta(
    baseline: Sequence[float], candidate: Sequence[float], iterations: int, seed: int
) -> tuple[float, float]:
    rng = random.Random(seed)
    samples = []
    for _ in range(iterations):
        baseline_sample = [rng.choice(baseline) for _ in baseline]
        candidate_sample = [rng.choice(candidate) for _ in candidate]
        samples.append(median(candidate_sample) - median(baseline_sample))
    samples.sort()
    return percentile(samples, 0.025), percentile(samples, 0.975)


def all_ac(results: Iterable[dict[str, Any]]) -> bool:
    for result in results:
        if result.get("verdict") not in (None, "AC"):
            return False
        detail = result.get("detail")
        if isinstance(detail, dict):
            total = detail.get("total_testcases")
            passed = detail.get("passed_testcases")
            if total is not None and passed is not None and total != passed:
                return False
    return True


def case_table(
    baseline_results: Sequence[dict[str, Any]],
    candidate_results: Sequence[dict[str, Any]],
) -> list[tuple[str, float, float, float]]:
    baseline_cases = [details_by_case(result) for result in baseline_results]
    candidate_cases = [details_by_case(result) for result in candidate_results]
    names = sorted(
        set.intersection(*(set(cases) for cases in baseline_cases + candidate_cases))
        if baseline_cases and candidate_cases
        else set()
    )
    rows = []
    for name in names:
        baseline_times = [float(cases[name]["current_time"]) for cases in baseline_cases]
        candidate_times = [float(cases[name]["current_time"]) for cases in candidate_cases]
        baseline_time = median(baseline_times)
        candidate_time = median(candidate_times)
        speedup = baseline_time / candidate_time if candidate_time else math.inf
        rows.append((name, baseline_time, candidate_time, speedup))
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare repeated baseline and candidate Ascend OJ results"
    )
    parser.add_argument("--baseline", nargs="+", type=Path, required=True)
    parser.add_argument("--candidate", nargs="+", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=9104)
    parser.add_argument("--minimum-gain", type=float, default=0.001)
    parser.add_argument("--require-runs", type=int, default=7)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    baseline_results = [load_result(path) for path in args.baseline]
    candidate_results = [load_result(path) for path in args.candidate]
    baseline_ranks = [rank_of(result) for result in baseline_results]
    candidate_ranks = [rank_of(result) for result in candidate_results]

    baseline_median = median(baseline_ranks)
    candidate_median = median(candidate_ranks)
    rank_gain = candidate_median - baseline_median
    baseline_mad = mad(baseline_ranks)
    threshold = max(args.minimum_gain, 2.0 * baseline_mad)
    ci_low, ci_high = bootstrap_median_delta(
        baseline_ranks, candidate_ranks, args.bootstrap, args.seed
    )

    print(f"baseline runs/median/MAD : {len(baseline_ranks)} / {baseline_median:.9f} / {baseline_mad:.9f}")
    print(f"candidate runs/median     : {len(candidate_ranks)} / {candidate_median:.9f}")
    print(f"median rank gain          : {rank_gain:+.9f}")
    print(f"acceptance threshold      : {threshold:.9f}")
    print(f"bootstrap 95% CI          : [{ci_low:+.9f}, {ci_high:+.9f}]")
    print(f"all functional runs AC    : {all_ac(baseline_results + candidate_results)}")

    rows = case_table(baseline_results, candidate_results)
    if rows:
        print("\ncase                  baseline(ms) candidate(ms) speedup")
        for name, baseline_time, candidate_time, speedup in rows:
            print(f"{name:<21} {baseline_time:>12.6f} {candidate_time:>13.6f} {speedup:>7.4f}x")

    enough_runs = (
        len(baseline_results) >= args.require_runs
        and len(candidate_results) >= args.require_runs
    )
    accepted = (
        enough_runs
        and all_ac(baseline_results + candidate_results)
        and rank_gain > threshold
        and ci_low > 0.0
    )
    if not enough_runs:
        print(f"\nNOT ACCEPTED: at least {args.require_runs} runs per side are required")
    else:
        print(f"\n{'ACCEPTED' if accepted else 'NOT ACCEPTED'}")
    return 0 if accepted else 2


if __name__ == "__main__":
    raise SystemExit(main())
