#!/usr/bin/env python3
"""Audit hidden-state and draft scores under strict, matched Top-K metrics."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_true_prediction_accuracy import (
    load_draft,
    load_requests,
    load_router_weights,
    request_indices,
)


def topk(scores, k):
    return np.argpartition(scores, -k)[-k:]


def summarize(predicted_scores, actual_scores):
    total = len(actual_scores)
    result = {}
    for k in (2, 8):
        overlap = 0
        exact = 0
        for predicted, actual in zip(predicted_scores, actual_scores):
            predicted_set = set(topk(predicted, k))
            actual_set = set(topk(actual, k))
            overlap += len(predicted_set & actual_set)
            exact += predicted_set == actual_set
        result[f"matched_top{k}_overlap"] = overlap / (total * k)
        result[f"exact_top{k}_set_rate"] = exact / total

    top1 = sum(int(np.argmax(predicted) == np.argmax(actual))
               for predicted, actual in zip(predicted_scores, actual_scores))
    result["top1_exact_accuracy"] = top1 / total

    predicted_top2_in_actual_top8 = 0
    any_in_top8 = 0
    both_in_top8 = 0
    for predicted, actual in zip(predicted_scores, actual_scores):
        predicted_set = set(topk(predicted, 2))
        actual_set = set(topk(actual, 8))
        hits = len(predicted_set & actual_set)
        predicted_top2_in_actual_top8 += hits
        any_in_top8 += hits > 0
        both_in_top8 += hits == 2
    result["top2_precision_against_actual_top8"] = predicted_top2_in_actual_top8 / (total * 2)
    result["top2_any_in_actual_top8"] = any_in_top8 / total
    result["top2_both_in_actual_top8"] = both_in_top8 / total
    result["events"] = total
    return result


def collect_direct(requests, validation, router_weights, distance):
    predicted_scores = []
    actual_scores = []
    for request_index in validation:
        _, records = requests[request_index]
        steps = sorted({step for step, _, kind in records if kind == 1})
        for step in steps:
            for source_layer in range(48 - distance):
                hidden = records.get((step, source_layer, 0))
                actual = records.get((step, source_layer + distance, 1))
                if hidden is not None and actual is not None:
                    predicted_scores.append(router_weights[source_layer + distance] @ hidden)
                    actual_scores.append(actual)
    return summarize(predicted_scores, actual_scores)


def collect_draft(requests, validation, draft_path):
    distance, models = load_draft(draft_path)
    predicted_scores = []
    actual_scores = []
    for request_index in validation:
        _, records = requests[request_index]
        steps = sorted({step for step, _, kind in records if kind == 1})
        for step in steps:
            for source_layer in range(48 - distance):
                hidden = records.get((step, source_layer, 0))
                actual = records.get((step, source_layer + distance, 1))
                if hidden is not None and actual is not None:
                    mean, inv_std, w1, b1, w2, b2 = models[source_layer]
                    predicted_scores.append(w2 @ (w1 @ ((hidden - mean) * inv_std) + b1) + b2)
                    actual_scores.append(actual)
    return summarize(predicted_scores, actual_scores)


def main(args):
    requests = load_requests(args.features)
    validation_names = set(json.loads(args.draft6.with_suffix(".json").read_text())["validation_requests"])
    _, validation = request_indices(requests, validation_names)
    router_weights = load_router_weights(args.model, args.gguf_python)
    result = {
        "validation_requests": [requests[index][0] for index in validation],
        "methods": {
            **{f"direct_hidden_d{distance}": collect_direct(
                requests, validation, router_weights, distance
            ) for distance in (3, 4, 6, 8)},
            "draft_d6": collect_draft(requests, validation, args.draft6),
            "draft_d8": collect_draft(requests, validation, args.draft8),
        },
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--gguf-python", type=Path, required=True)
    parser.add_argument("--draft6", type=Path, required=True)
    parser.add_argument("--draft8", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args())
