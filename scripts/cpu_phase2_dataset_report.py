#!/usr/bin/env python3
"""Report phase-2 prefetch results by dataset, domain, and prompt length."""
import argparse
import csv
import json
import math
from pathlib import Path
import re


def percentile(values, value):
    return sorted(values)[math.ceil(len(values) * value) - 1]


def summarize(rows):
    ttft = [row["ttft_ms"] for row in rows]
    intervals = [value for row in rows for value in row["token_ms"]]
    return {
        "requests": len(rows),
        "prompt_tokens": sum(row["prompt_tokens"] for row in rows),
        "prompt_tokens_mean": sum(row["prompt_tokens"] for row in rows) / len(rows),
        "ttft_mean_ms": sum(ttft) / len(ttft),
        "ttft_p99_ms": percentile(ttft, 0.99),
        "prefill_tok_s": sum(row["prompt_tokens"] for row in rows) / (sum(row["prefill_ms"] for row in rows) / 1000),
        "decode_tpot_ms": sum(intervals) / len(intervals),
        "decode_p99_ms": percentile(intervals, 0.99),
        "decode_tok_s": len(intervals) / (sum(intervals) / 1000),
        "output_tok_s": sum(row["generated_tokens"] for row in rows) / (sum(row["wall_ms"] for row in rows) / 1000),
    }


def request_counters(path):
    result = {}
    request_id = None
    for line in path.read_text().splitlines():
        if line.startswith("M0 request "):
            request_id = line.split()[2]
            result[request_id] = {}
        elif request_id and line.startswith(("ssd_moe_cache:", "moe_prefetch_prefill:", "moe_prefetch_cache:")):
            name = line.split(":", 1)[0]
            result[request_id][name] = {key: float(value) for key, value in re.findall(r"(\w+)=([0-9.]+)", line)}
    return result


def groups(request, metadata):
    request_id = request["id"]
    item = metadata[request_id]
    tokens = len(item["prompt_tokens"])
    if request_id.startswith("mtbench_"):
        dataset = "mt_bench"
    elif request_id.startswith("longbench_"):
        dataset = "longbench"
    else:
        dataset = "local"
    length = "short" if tokens <= 256 else "medium" if tokens <= 768 else "long"
    return ("all", "dataset/" + dataset, "domain/" + item["domain"], "length/" + length)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--logs", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    report = json.loads((args.work / "report.json").read_text())
    metadata = {row["id"]: row for row in json.loads(args.input.read_text())["requests"]}
    runs = {
        "cyclic_h48": report["runs"]["timing-p2_cyclic_h48-r0"],
        "full": report["runs"]["timing-p2_full-r0"],
    }
    counters = {
        "cyclic_h48": request_counters(args.logs / "timing-p2_cyclic_h48-r0.log"),
        "full": request_counters(args.logs / "timing-p2_full-r0.log"),
    }
    grouped = {}
    for mode, run in runs.items():
        for row in run["requests"]:
            for group in groups(row, metadata):
                grouped.setdefault(group, {}).setdefault(mode, []).append(row)
    output = {}
    for group, modes in grouped.items():
        output[group] = {}
        for mode, rows in modes.items():
            stats = summarize(rows)
            values = [counters[mode][row["id"]] for row in rows]
            hits = sum(value["ssd_moe_cache"]["hits"] for value in values)
            misses = sum(value["ssd_moe_cache"]["misses"] for value in values)
            stats["counters"] = {
                "cache_hit_rate_pct": 100 * hits / (hits + misses),
                "ssd_read_mib": sum(value["ssd_moe_cache"]["disk"] for value in values),
                "ssd_io_ms": sum(value["ssd_moe_cache"]["io"] for value in values),
                "cache_evictions": sum(value["ssd_moe_cache"]["evictions"] for value in values),
                "direct_reads": sum(value["ssd_moe_cache"]["direct_reads"] for value in values),
                "prefill_demand_wait_ms": sum(value["moe_prefetch_prefill"]["wait_us"] for value in values) / 1000,
                "cyclic_evictions": sum(value["moe_prefetch_cache"]["cyclic_evictions"] for value in values),
            }
            output[group][mode] = stats
        full = output[group]["full"]
        cyclic = output[group]["cyclic_h48"]
        output[group]["delta_pct"] = {
            "ttft_mean": 100 * (full["ttft_mean_ms"] - cyclic["ttft_mean_ms"]) / full["ttft_mean_ms"],
            "ttft_p99": 100 * (full["ttft_p99_ms"] - cyclic["ttft_p99_ms"]) / full["ttft_p99_ms"],
            "prefill_tok_s": 100 * (cyclic["prefill_tok_s"] / full["prefill_tok_s"] - 1),
            "decode_tpot": 100 * (full["decode_tpot_ms"] - cyclic["decode_tpot_ms"]) / full["decode_tpot_ms"],
            "decode_p99": 100 * (full["decode_p99_ms"] - cyclic["decode_p99_ms"]) / full["decode_p99_ms"],
            "output_tok_s": 100 * (cyclic["output_tok_s"] / full["output_tok_s"] - 1),
            "ssd_read_mib": 100 * (full["counters"]["ssd_read_mib"] - cyclic["counters"]["ssd_read_mib"]) / full["counters"]["ssd_read_mib"],
            "ssd_io_ms": 100 * (full["counters"]["ssd_io_ms"] - cyclic["counters"]["ssd_io_ms"]) / full["counters"]["ssd_io_ms"],
            "cache_evictions": 100 * (full["counters"]["cache_evictions"] - cyclic["counters"]["cache_evictions"]) / full["counters"]["cache_evictions"],
            "prefill_demand_wait_ms": 100 * (full["counters"]["prefill_demand_wait_ms"] - cyclic["counters"]["prefill_demand_wait_ms"]) / full["counters"]["prefill_demand_wait_ms"],
        }
    result = {
        "input": str(args.input),
        "groups": output,
        "token_identical": {name: all(values.values()) for name, values in report["timing_tokens_identical"].items()},
        "invariants": report["invariants"],
        "limitations": [
            "One timing round per mode for expanded coverage.",
            "P99 is the observed maximum in groups with fewer than 100 samples.",
            "OS page cache is uncontrolled; SSD counters are logical completed read requests.",
        ],
    }
    (args.output / "grouped-report.json").write_text(json.dumps(result, indent=2) + "\n")
    fields = ["group", "requests", "full_ttft_ms", "cyclic_ttft_ms", "ttft_delta_pct", "full_prefill_tok_s", "cyclic_prefill_tok_s", "prefill_delta_pct", "decode_p99_delta_pct", "output_delta_pct", "ssd_read_delta_pct", "prefill_wait_delta_pct"]
    with (args.output / "grouped-summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for group, value in output.items():
            writer.writerow({
                "group": group,
                "requests": value["full"]["requests"],
                "full_ttft_ms": value["full"]["ttft_mean_ms"],
                "cyclic_ttft_ms": value["cyclic_h48"]["ttft_mean_ms"],
                "ttft_delta_pct": value["delta_pct"]["ttft_mean"],
                "full_prefill_tok_s": value["full"]["prefill_tok_s"],
                "cyclic_prefill_tok_s": value["cyclic_h48"]["prefill_tok_s"],
                "prefill_delta_pct": value["delta_pct"]["prefill_tok_s"],
                "decode_p99_delta_pct": value["delta_pct"]["decode_p99"],
                "output_delta_pct": value["delta_pct"]["output_tok_s"],
                "ssd_read_delta_pct": value["delta_pct"]["ssd_read_mib"],
                "prefill_wait_delta_pct": value["delta_pct"]["prefill_demand_wait_ms"],
            })


if __name__ == "__main__":
    main()
