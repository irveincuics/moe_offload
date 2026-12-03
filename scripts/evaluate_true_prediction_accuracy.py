#!/usr/bin/env python3
"""Compare expert predictors against the true target-layer Top-8 router output."""

import argparse
import hashlib
import json
from pathlib import Path
import struct
import sys

import numpy as np


def read_features(path):
    data = path.read_bytes()
    records = {}
    offset = 0
    while offset < len(data):
        step, layer, kind, count = struct.unpack_from("<4i", data, offset)
        offset += 16
        dtype = "<i4" if kind == 3 else "<f4"
        records[(step, layer, kind)] = np.frombuffer(
            data, dtype=dtype, count=count, offset=offset
        ).copy()
        offset += count * 4
    return records


def load_requests(root):
    requests = []
    seen = set()
    for path in sorted(root.glob("*/features.bin")):
        digest = hashlib.sha256(path.read_bytes()).digest()
        if digest in seen:
            continue
        seen.add(digest)
        requests.append((path.parent.name, read_features(path)))
    return requests


def load_router_weights(model_path, gguf_python):
    sys.path.insert(0, str(gguf_python))
    from gguf import GGUFReader

    reader = GGUFReader(model_path, "r")
    tensors = {tensor.name: tensor for tensor in reader.tensors}
    return [
        np.asarray(tensors[f"blk.{layer}.ffn_gate_inp.weight"].data, dtype=np.float32)
        for layer in range(48)
    ]


def load_draft(path):
    data = path.read_bytes()
    magic, version, layers, experts, width, distance, rank, trained_layers = struct.unpack_from(
        "<8s7I", data, 0
    )
    assert magic == b"MOEDRFT1" and version == 1 and layers == 48 and experts == 128
    offset = struct.calcsize("<8s7I")
    models = []
    for _ in range(trained_layers):
        arrays = []
        for shape in ((width,), (width,), (rank, width), (rank,), (experts, rank), (experts,)):
            count = int(np.prod(shape))
            arrays.append(np.frombuffer(data, dtype="<f4", count=count, offset=offset).reshape(shape))
            offset += count * 4
        models.append(arrays)
    return distance, models


def request_indices(requests, validation_names):
    validation = [i for i, (name, _) in enumerate(requests) if name in validation_names]
    training = [i for i in range(len(requests)) if i not in validation]
    return training, validation


def rows(requests, indices, distance):
    result = []
    for request_index in indices:
        name, records = requests[request_index]
        steps = sorted({step for step, _, kind in records if kind == 3})
        for step in steps:
            for source_layer in range(48 - distance):
                hidden = records.get((step, source_layer, 0))
                source_top8 = records.get((step, source_layer, 3))
                target_top8 = records.get((step, source_layer + distance, 3))
                if hidden is not None and source_top8 is not None and target_top8 is not None:
                    result.append((name, step, source_layer, hidden, source_top8, target_top8))
    return result


def metrics(predictions, labels, admitted=None):
    predictions = np.asarray(predictions)
    labels = np.asarray(labels)
    correct = (predictions[:, :, None] == labels[:, None, :]).any(axis=2)
    if admitted is None:
        admitted = np.ones_like(correct, dtype=bool)
    admitted = np.asarray(admitted, dtype=bool)
    selected = int(admitted.sum())
    hits = int((correct & admitted).sum())
    event_hits = (correct & admitted).sum(axis=1)
    emitted = admitted.sum(axis=1)
    active = emitted > 0
    return {
        "events": int(len(labels)),
        "predictions": selected,
        "predictions_per_event": selected / len(labels),
        "precision": hits / selected,
        "recall_of_true_top8": hits / (len(labels) * 8),
        "correct_experts_per_event": hits / len(labels),
        "any_correct_event_rate": float((event_hits > 0).mean()),
        "both_correct_event_rate": float(((event_hits == 2) & (emitted == 2)).mean()),
        "zero_prediction_event_rate": float((~active).mean()),
    }


def direct_predictions(eval_rows, router_weights, distance):
    predictions = []
    labels = []
    for _, _, source_layer, hidden, _, target in eval_rows:
        scores = router_weights[source_layer + distance] @ hidden
        predictions.append(np.argpartition(scores, -2)[-2:])
        labels.append(target)
    return metrics(predictions, labels)


def draft_predictions(eval_rows, models, margin=None):
    predictions = []
    labels = []
    admitted = []
    for _, _, source_layer, hidden, _, target in eval_rows:
        mean, inv_std, w1, b1, w2, b2 = models[source_layer]
        scores = w2 @ (w1 @ ((hidden - mean) * inv_std) + b1) + b2
        order = np.argsort(scores)
        candidates = order[-2:]
        predictions.append(candidates)
        labels.append(target)
        if margin is None:
            admitted.append([True, True])
        else:
            admitted.append((scores[candidates] - scores[order[-8]] >= margin).tolist())
    return metrics(predictions, labels, admitted)


def previous_token_predictions(requests, validation, distance):
    predictions = []
    labels = []
    for request_index in validation:
        _, records = requests[request_index]
        steps = sorted({step for step, _, kind in records if kind == 3})
        for previous_step, step in zip(steps, steps[1:]):
            for target_layer in range(distance, 48):
                previous = records.get((previous_step, target_layer, 3))
                target = records.get((step, target_layer, 3))
                if previous is not None and target is not None:
                    predictions.append(previous[:2])
                    labels.append(target)
    return metrics(predictions, labels)


def transition_predictions(requests, training, validation, distance):
    tables = []
    for source_layer in range(48 - distance):
        counts = np.ones((128, 128), dtype=np.float64)
        source_counts = np.full(128, 128, dtype=np.float64)
        for _, _, layer, _, source, target in rows(requests, training, distance):
            if layer == source_layer:
                counts[np.ix_(source, target)] += 1
                source_counts[source] += 1
        tables.append(counts / source_counts[:, None])

    predictions = []
    labels = []
    for _, _, source_layer, _, source, target in rows(requests, validation, distance):
        scores = tables[source_layer][source].sum(axis=0)
        predictions.append(np.argpartition(scores, -2)[-2:])
        labels.append(target)
    return metrics(predictions, labels)


def main(args):
    requests = load_requests(args.features)
    validation_names = set(json.loads(args.draft6.with_suffix(".json").read_text())["validation_requests"])
    training, validation = request_indices(requests, validation_names)
    router_weights = load_router_weights(args.model, args.gguf_python)

    result = {
        "definition": {
            "precision": "predicted experts that occur in the true target-layer Top-8 / emitted experts",
            "recall_of_true_top8": "correctly predicted target experts / all true target-layer Top-8 experts",
            "any_correct_event_rate": "events with at least one correct prediction / prediction events",
            "both_correct_event_rate": "events where both Top-2 predictions are in true Top-8 / prediction events",
        },
        "dataset": {
            "requests": len(requests),
            "training_requests": [requests[i][0] for i in training],
            "validation_requests": [requests[i][0] for i in validation],
        },
        "methods": {},
    }

    for distance in (3, 4, 6, 8):
        eval_rows = rows(requests, validation, distance)
        result["methods"][f"direct_hidden_d{distance}"] = direct_predictions(
            eval_rows, router_weights, distance
        )

    for path in (args.draft6, args.draft8):
        distance, models = load_draft(path)
        eval_rows = rows(requests, validation, distance)
        result["methods"][f"draft_d{distance}"] = draft_predictions(eval_rows, models)
        result["methods"][f"draft_d{distance}_margin015"] = draft_predictions(
            eval_rows, models, 0.15
        )

    result["methods"]["previous_token_same_layer_top2"] = previous_token_predictions(
        requests, validation, 6
    )
    result["methods"]["trained_transition_d6"] = transition_predictions(
        requests, training, validation, 6
    )
    result["random_top2_expected"] = {
        "precision": 8 / 128,
        "recall_of_true_top8": 2 / 128,
        "any_correct_event_rate": 1 - (120 * 119) / (128 * 127),
        "both_correct_event_rate": (8 * 7) / (128 * 127),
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
