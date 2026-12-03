#!/usr/bin/env python3
"""Train per-layer low-rank draft routers from moe-m0 feature captures."""

import argparse
import hashlib
import json
from pathlib import Path
import struct

import numpy as np


def read_features(path):
    data = path.read_bytes()
    offset = 0
    records = {}
    while offset < len(data):
        step, layer, kind, count = struct.unpack_from('<4i', data, offset)
        offset += 16
        dtype = '<i4' if kind == 3 else '<f4'
        values = np.frombuffer(data, dtype=dtype, count=count, offset=offset).copy()
        offset += count * 4
        records[(step, layer, kind)] = values
    return records


def load_requests(root, distance):
    requests = []
    seen = set()
    for path in sorted(root.glob('*/features.bin')):
        digest = hashlib.sha256(path.read_bytes()).digest()
        if digest in seen:
            continue
        seen.add(digest)
        records = read_features(path)
        samples = {layer: [] for layer in range(48 - distance)}
        for step, layer, kind in records:
            if kind != 0 or layer >= 48 - distance:
                continue
            target = records.get((step, layer + distance, 3))
            if target is not None:
                samples[layer].append((records[(step, layer, 0)], target))
        requests.append((path.parent.name, samples))
    return requests


def arrays(requests, layer, split):
    rows = [sample for index in split for sample in requests[index][1][layer]]
    hidden = np.stack([row[0] for row in rows]).astype(np.float64)
    selected = np.stack([row[1] for row in rows])
    labels = np.zeros((len(rows), 128), dtype=np.float64)
    np.put_along_axis(labels, selected, 1, axis=1)
    return hidden, labels


def factor_ridge(hidden, labels, rank, ridge):
    mean = hidden.mean(axis=0)
    inv_std = 1 / np.maximum(hidden.std(axis=0), 1e-3)
    x = (hidden - mean) * inv_std
    bias = labels.mean(axis=0)
    y = labels - bias
    alpha = np.linalg.solve(x @ x.T + ridge * np.eye(len(x)), y)
    weight = x.T @ alpha
    eigenvalues, vectors = np.linalg.eigh(weight.T @ weight)
    order = np.argsort(eigenvalues)[::-1][:rank]
    singular = np.sqrt(np.maximum(eigenvalues[order], 1e-12))
    right = vectors[:, order]
    left = weight @ (right / singular)
    root = np.sqrt(singular)
    w1 = (left * root).T
    w2 = right * root
    return mean, inv_std, w1, np.zeros(rank), w2, bias


def predict(hidden, model):
    mean, inv_std, w1, b1, w2, b2 = model
    return (((hidden - mean) * inv_std) @ w1.T + b1) @ w2.T + b2


def hit_rate(logits, labels):
    predicted = np.argpartition(logits, -2, axis=1)[:, -2:]
    return np.take_along_axis(labels, predicted, axis=1).mean()


def gating_sweep(models, requests, validation):
    thresholds = (0.0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.25)
    totals = {threshold: [0, 0, 0] for threshold in thresholds}
    for layer, model in enumerate(models):
        hidden, labels = arrays(requests, layer, validation)
        scores = predict(hidden, model)
        order = np.argsort(scores, axis=1)
        candidates = order[:, -2:]
        margins = np.take_along_axis(scores, candidates, axis=1) - scores[np.arange(len(scores)), order[:, -8]][:, None]
        correct = np.take_along_axis(labels, candidates, axis=1)
        for threshold in thresholds:
            admitted = margins >= threshold
            totals[threshold][0] += int(admitted.sum())
            totals[threshold][1] += int((correct * admitted).sum())
            totals[threshold][2] += len(scores)
    return {str(threshold): dict(
                predictions_per_sample=selected / samples,
                admitted_precision=hits / selected if selected else 0.0,
                correct_predictions_per_sample=hits / samples)
            for threshold, (selected, hits, samples) in totals.items()}


def train(args):
    requests = load_requests(args.features, args.distance)
    if len(requests) < 5:
        raise ValueError('at least five distinct feature captures are required')
    # Interleave the holdout requests so every workload family is represented.
    validation = list(range(4, len(requests), 5))
    training = [index for index in range(len(requests)) if index not in validation]
    layers = 48 - args.distance
    trained = []
    metrics = []
    for layer in range(layers):
        train_hidden, train_labels = arrays(requests, layer, training)
        val_hidden, val_labels = arrays(requests, layer, validation)
        model = factor_ridge(train_hidden, train_labels, args.rank, args.ridge)
        train_hit = hit_rate(predict(train_hidden, model), train_labels)
        validation_hit = hit_rate(predict(val_hidden, model), val_labels)
        trained.append(model)
        metrics.append(dict(source_layer=layer, target_layer=layer + args.distance,
                            train_samples=len(train_hidden), validation_samples=len(val_hidden),
                            train_top2_hit_rate=float(train_hit), validation_top2_hit_rate=float(validation_hit)))
        print('layer=%d target=%d train_hit=%.4f val_hit=%.4f' %
              (layer, layer + args.distance, train_hit, validation_hit), flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('wb') as output:
        output.write(struct.pack('<8s7I', b'MOEDRFT1', 1, 48, 128,
                                 trained[0][0].size, args.distance, args.rank, layers))
        for model in trained:
            for values in model:
                output.write(np.asarray(values, dtype='<f4').tobytes())

    summary = dict(distance=args.distance, rank=args.rank, ridge=args.ridge,
                   training_requests=[requests[index][0] for index in training],
                   validation_requests=[requests[index][0] for index in validation],
                   mean_train_top2_hit_rate=float(np.mean([row['train_top2_hit_rate'] for row in metrics])),
                   mean_validation_top2_hit_rate=float(np.mean([row['validation_top2_hit_rate'] for row in metrics])),
                   validation_gating=gating_sweep(trained, requests, validation),
                   layers=metrics)
    args.output.with_suffix('.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps({key: value for key, value in summary.items() if key != 'layers'}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--features', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--distance', type=int, default=6)
    parser.add_argument('--rank', type=int, default=64)
    parser.add_argument('--ridge', type=float, default=1.0)
    train(parser.parse_args())
