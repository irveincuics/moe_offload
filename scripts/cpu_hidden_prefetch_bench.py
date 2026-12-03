#!/usr/bin/env python3
"""Run matched SSD/UMA prefetch experiments in the existing container."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import re
import subprocess
import time

ROOT = Path('/ssd/test/prefetch-cpu-hidden-20261102')
WORK = Path('/workspace/results/prefetch-cpu-hidden-20261102')
BINARY = Path('/ssd/test/prefetch-phase2-20261118/build/bin/llama-moe-m0')
INPUT = None
DRAFT_MODEL = None


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')


def config(mode, name, correctness):
    batch = 64 if mode.endswith('_b64') else 32
    mode = mode.removesuffix('_b64')
    result = dict(
        model='/ssd/models/Qwen3-30B-A3B-GGUF/Qwen3-30B-A3B-BF16.gguf',
        pack='/ssd/test/ssd-pack-20261008/weights/Qwen3-30B-A3B-BF16.experts.gguf',
        output=str(ROOT/name),
        input=str(INPUT) if INPUT else '/ssd/datasets/frozen/ac-prefetch-20261012/input-%d.json' % (4 if correctness else 32),
        baseline='async', action='replay', cache_mib=8192, history_reserve_mib=64,
        workers=4, batch=batch, threads=4, gpu_layers=99, gpu_experts=True,
        diagnostic=False, verify_weights=False, save_logits=correctness, ssd_stats=True,
        zero_copy=True, prefetch=mode, prefetch_count=2, prefetch_distance=4,
        prefill_prefetch_count=16, prefill_prefetch_slots=64, cpu_decode_prefetch_slots=4,
        cpu_decode_temporal_weight=1.0, cpu_async=True, history_bank='', b_adapter='', b_margin=0.25)
    if mode == 'cpu_sync':
        result.update(prefetch='cpu', cpu_async=False)
    if mode in ('cpu_early', 'cpu_handoff', 'cpu_joint'):
        result.update(prefetch='cpu', cpu_prefill_early_poll=mode != 'cpu_handoff',
                      cpu_handoff_layers=8 if mode != 'cpu_early' else 0)
    if mode in ('cpu_handoff32', 'cpu_joint32'):
        result.update(prefetch='cpu', cpu_prefill_early_poll=mode == 'cpu_joint32', cpu_handoff_layers=32)
    if mode == 'cpu_history':
        result.update(prefill_prefetch_count=8, prefill_prefetch_slots=32)
    if mode == 'none':
        result.update(prefetch_count=0, prefill_prefetch_count=0, prefill_prefetch_slots=0)
    if mode == 'draft_collect':
        result.update(prefetch='none', prefetch_count=0, prefill_prefetch_count=0,
                      prefill_prefetch_slots=0, capture_features=True, batch=64)
    if mode.startswith('p2_'):
        variants = {
            'p2_full': {},
            'p2_cyclic': dict(cpu_cyclic_cache=True),
            'p2_cyclic_h0': dict(cpu_cyclic_cache=True, cpu_handoff_layers=0),
            'p2_cyclic_h48': dict(cpu_cyclic_cache=True, cpu_handoff_layers=48),
            'p2_d3': dict(cpu_cyclic_cache=True, cpu_handoff_layers=48, prefetch_distance=3),
            'p2_d5': dict(cpu_cyclic_cache=True, cpu_handoff_layers=48, prefetch_distance=5),
            'p2_d6': dict(cpu_cyclic_cache=True, cpu_handoff_layers=48, prefetch_distance=6),
            'p2_d6_s12': dict(cpu_cyclic_cache=True, cpu_handoff_layers=48,
                              cpu_decode_prefetch_slots=12, cpu_prefill_distance=4,
                              cpu_decode_distance=6, cpu_ssd_max_slots=12),
            'p2_d8_s16': dict(cpu_cyclic_cache=True, cpu_handoff_layers=48,
                              cpu_decode_prefetch_slots=16, cpu_prefill_distance=4,
                              cpu_decode_distance=8, cpu_ssd_max_slots=16),
            'p2_pd43': dict(cpu_cyclic_cache=True, cpu_handoff_layers=48,
                            cpu_prefill_distance=4, cpu_decode_distance=3),
            'p2_pd43_s6': dict(cpu_cyclic_cache=True, cpu_handoff_layers=48, cpu_decode_prefetch_slots=6,
                               cpu_prefill_distance=4, cpu_decode_distance=3),
            'p2_pd43_s8': dict(cpu_cyclic_cache=True, cpu_handoff_layers=48, cpu_decode_prefetch_slots=8,
                               cpu_prefill_distance=4, cpu_decode_distance=3),
            'p2_pd43_c1s6': dict(cpu_cyclic_cache=True, cpu_handoff_layers=48, prefetch_count=1,
                                 cpu_decode_prefetch_slots=6, cpu_prefill_distance=4, cpu_decode_distance=3),
            'p2_pd43_io2': dict(cpu_cyclic_cache=True, cpu_handoff_layers=48,
                                cpu_decode_prefetch_slots=6, cpu_prefill_distance=4,
                                cpu_decode_distance=3, cpu_decode_io_workers=2),
            'p2_pd44_s8': dict(cpu_cyclic_cache=True, cpu_handoff_layers=48, cpu_decode_prefetch_slots=8,
                               cpu_prefill_distance=4, cpu_decode_distance=4),
            'p2_pd43_ssd': dict(cpu_cyclic_cache=True, cpu_handoff_layers=48, cpu_decode_prefetch_slots=6,
                                cpu_prefill_distance=4, cpu_decode_distance=3, cpu_ssd_aware=True,
                                cpu_ssd_max_slots=8, cpu_ssd_deadline_scale=1.0, cpu_ssd_retain=True),
            'p2_pd43_ssd_retain6': dict(cpu_cyclic_cache=True, cpu_handoff_layers=48,
                                        cpu_decode_prefetch_slots=6, cpu_prefill_distance=4,
                                        cpu_decode_distance=3, cpu_ssd_aware=True,
                                        cpu_ssd_max_slots=6, cpu_ssd_deadline_scale=1.0,
                                        cpu_ssd_retain=True),
            'p2_pd43_ssd_cancel6': dict(cpu_cyclic_cache=True, cpu_handoff_layers=48,
                                        cpu_decode_prefetch_slots=6, cpu_prefill_distance=4,
                                        cpu_decode_distance=3, cpu_ssd_aware=True,
                                        cpu_ssd_max_slots=6, cpu_ssd_deadline_scale=1.0,
                                        cpu_ssd_retain=False),
            'p2_pd43_ssd_lfu6': dict(cpu_cyclic_cache=True, cpu_handoff_layers=48,
                                     cpu_decode_prefetch_slots=6, cpu_prefill_distance=4,
                                     cpu_decode_distance=3, cpu_ssd_aware=True,
                                     cpu_ssd_max_slots=6, cpu_ssd_deadline_scale=1.0,
                                     cpu_ssd_retain=False, cpu_ssd_reuse=True,
                                     cpu_ssd_reuse_decay_steps=1),
            'p2_pd43_ssd_lfu11': dict(cpu_cyclic_cache=True, cpu_handoff_layers=48,
                                      cpu_decode_prefetch_slots=6, cpu_prefill_distance=4,
                                      cpu_decode_distance=3, cpu_ssd_aware=True,
                                      cpu_ssd_max_slots=6, cpu_ssd_deadline_scale=1.1,
                                      cpu_ssd_retain=False, cpu_ssd_reuse=True,
                                      cpu_ssd_reuse_decay_steps=1),
            'p2_pd43_ssd_admit50': dict(cpu_cyclic_cache=True, cpu_handoff_layers=48,
                                        cpu_decode_prefetch_slots=6, cpu_prefill_distance=4,
                                        cpu_decode_distance=3, cpu_ssd_aware=True,
                                        cpu_ssd_max_slots=6, cpu_ssd_deadline_scale=1.1,
                                        cpu_ssd_retain=False, cpu_ssd_reuse_decay_steps=1,
                                        cpu_ssd_admission_ratio=0.5),
            'p2_pd43_ssd_admit70': dict(cpu_cyclic_cache=True, cpu_handoff_layers=48,
                                        cpu_decode_prefetch_slots=6, cpu_prefill_distance=4,
                                        cpu_decode_distance=3, cpu_ssd_aware=True,
                                        cpu_ssd_max_slots=6, cpu_ssd_deadline_scale=1.1,
                                        cpu_ssd_retain=False, cpu_ssd_reuse_decay_steps=1,
                                        cpu_ssd_admission_ratio=0.7),
            'p2_pd43_ssd_lfu4': dict(cpu_cyclic_cache=True, cpu_handoff_layers=48,
                                     cpu_decode_prefetch_slots=6, cpu_prefill_distance=4,
                                     cpu_decode_distance=3, cpu_ssd_aware=True,
                                     cpu_ssd_max_slots=6, cpu_ssd_deadline_scale=1.0,
                                     cpu_ssd_retain=False, cpu_ssd_reuse=True,
                                     cpu_ssd_reuse_decay_steps=4),
            'p2_pd43_ssd_noretain': dict(cpu_cyclic_cache=True, cpu_handoff_layers=48, cpu_decode_prefetch_slots=6,
                                         cpu_prefill_distance=4, cpu_decode_distance=3, cpu_ssd_aware=True,
                                         cpu_ssd_max_slots=8, cpu_ssd_deadline_scale=1.0, cpu_ssd_retain=False),
            'p2_draft_d6': dict(cpu_cyclic_cache=True, cpu_handoff_layers=48,
                                cpu_decode_prefetch_slots=12, cpu_prefill_distance=4,
                                cpu_decode_distance=6, cpu_ssd_max_slots=12,
                                cpu_draft_model=str(DRAFT_MODEL), b_margin=0.0),
            'p2_draft_d6_g15': dict(cpu_cyclic_cache=True, cpu_handoff_layers=48,
                                    cpu_decode_prefetch_slots=12, cpu_prefill_distance=4,
                                    cpu_decode_distance=6, cpu_ssd_max_slots=12,
                                    cpu_draft_model=str(DRAFT_MODEL), b_margin=0.15),
            'p2_draft_d6_g20': dict(cpu_cyclic_cache=True, cpu_handoff_layers=48,
                                    cpu_decode_prefetch_slots=12, cpu_prefill_distance=4,
                                    cpu_decode_distance=6, cpu_ssd_max_slots=12,
                                    cpu_draft_model=str(DRAFT_MODEL), b_margin=0.20),
            'p2_draft_d8': dict(cpu_cyclic_cache=True, cpu_handoff_layers=48,
                                cpu_decode_prefetch_slots=16, cpu_prefill_distance=4,
                                cpu_decode_distance=8, cpu_ssd_max_slots=16,
                                cpu_draft_model=str(DRAFT_MODEL), b_margin=0.0),
        }
        result.update(prefetch='cpu', batch=64, cpu_handoff_layers=32,
                      cpu_prefill_early_poll=False, cpu_prefill_io_workers=4,
                      cpu_cyclic_cache=False)
        result.update(variants[mode])
    return result


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(mode, name, correctness):
    cfg = config(mode, name, correctness)
    write(WORK/(name+'.json'), cfg)
    print('START', name, flush=True)
    binary_sha256 = digest(BINARY)
    library_sha256 = {p.name: digest(p) for p in sorted(BINARY.parent.glob('*.so'))}
    start = time.time()
    with (ROOT/(name+'.log')).open('x') as log:
        result = subprocess.run([str(BINARY), str(WORK/(name+'.json'))], stdout=log, stderr=subprocess.STDOUT)
    write(ROOT/(name+'.status.json'), dict(returncode=result.returncode, elapsed_s=time.time()-start,
          binary_sha256=binary_sha256, library_sha256=library_sha256,
          mode=mode, correctness=correctness))
    if result.returncode:
        print((ROOT/(name+'.log')).read_text()[-6000:], flush=True)
        raise SystemExit(result.returncode)
    rows = json.loads((ROOT/name/'metrics.json').read_text())
    print('DONE', name, json.dumps(summarize(rows)), flush=True)


def percentile(values, p):
    return sorted(values)[math.ceil(len(values)*p)-1]


def summarize(rows):
    ttft = [r['ttft_ms'] for r in rows]
    intervals = [t for r in rows for t in r['token_ms']]
    seconds = sum(r['wall_ms'] for r in rows)/1000
    early = [t for r in rows for t in r['token_ms'][:8]]
    return dict(requests=len(rows), ttft_mean_ms=sum(ttft)/len(ttft), ttft_p99_ms=percentile(ttft, .99),
        prefill_tok_s=sum(r['prompt_tokens'] for r in rows)/(sum(r['prefill_ms'] for r in rows)/1000),
        decode_tpot_ms=sum(intervals)/len(intervals), decode_p99_ms=percentile(intervals, .99),
        decode_tok_s=len(intervals)/(sum(intervals)/1000),
        output_tok_s=sum(r['generated_tokens'] for r in rows)/seconds,
        first_decode_mean_ms=sum(r['token_ms'][0] for r in rows)/len(rows),
        first8_decode_mean_ms=sum(early)/len(early),
        peak_process_rss_kib=max(r['peak_process_rss_kib'] for r in rows))


def report():
    results = {}
    for status_file in sorted(ROOT.glob('*.status.json')):
        name = status_file.name.removesuffix('.status.json')
        status = json.loads(status_file.read_text())
        if status['returncode']:
            continue
        rows = json.loads((ROOT/name/'metrics.json').read_text())
        stats = {}
        for line in (ROOT/(name+'.log')).read_text().splitlines():
            prefix = line.split(':', 1)[0]
            if prefix not in ('ssd_moe_cache', 'moe_prefetch', 'moe_prefetch_prefill', 'moe_prefetch_cpu',
                              'moe_prefetch_phase', 'moe_prefetch_cache', 'moe_prefetch_ssd'):
                continue
            target = stats.setdefault(prefix, {})
            for key, value in re.findall(r'(\w+)=([0-9.]+)', line):
                if key in ('resident', 'peak_bytes', 'router_bytes', 'async'):
                    target[key] = max(target.get(key, 0), float(value))
                else:
                    target[key] = target.get(key, 0) + float(value)
        cache = stats['ssd_moe_cache']
        cache['hit_rate'] = 100 * cache['hits'] / (cache['hits'] + cache['misses'])
        results[name] = dict(status=status, config=json.loads((WORK/(name+'.json')).read_text()),
                             metrics=summarize(rows), counters=stats, requests=rows)
    checks = {}
    token_checks = {}
    # Compare identical batch sizes: changing GEMM shapes can change floating-point results.
    for name, data in results.items():
        batch = data['config']['batch']
        if data['status']['correctness']:
            baseline = next((ROOT/k for k,v in results.items() if v['status']['correctness']
                             and v['config']['batch'] == batch and v['config']['prefetch'] == 'none'), None)
            if baseline:
                checks[name] = {p.parent.name: digest(p) == digest(ROOT/name/p.parent.name/'logits.f32')
                               for p in baseline.glob('*/logits.f32')}
        else:
            candidates = [v for v in results.values() if not v['status']['correctness']
                          and v['config']['batch'] == batch and v['config']['input'] == data['config']['input']]
            if candidates:
                reference_run = next((v for v in candidates
                    if v['status']['mode'].removesuffix('_b64') in ('none', 'cpu')), candidates[0])
                reference = {r['id']: r['greedy_tokens'] for r in reference_run['requests']}
                token_checks[name] = {r['id']: r['greedy_tokens'] == reference[r['id']] for r in data['requests']}
    invariants = {}
    for name, data in results.items():
        counters = data['counters']
        cache = counters['ssd_moe_cache']
        check = dict(zero_copy_active=cache['zero_copy_binds'] > 0,
                     no_payload_copy=cache['backend_copy'] == 0,
                     no_zero_copy_fallback=cache['zero_copy_fallbacks'] == 0)
        cfg = data['config']
        if cfg['prefetch'] == 'cpu':
            prefill_distance = cfg.get('cpu_prefill_distance', cfg['prefetch_distance'])
            decode_distance = cfg.get('cpu_decode_distance', cfg['prefetch_distance'])
            expected_jobs = sum(
                (48-prefill_distance) * (math.ceil(r['prompt_tokens']/cfg['batch']) if cfg['prefill_prefetch_count'] else 0) +
                (48-decode_distance) * (r['generated_tokens']-1 if cfg['prefetch_count'] else 0)
                for r in data['requests'])
            check['one_prediction_per_layer'] = counters['moe_prefetch_cpu']['jobs'] == expected_jobs
            check['no_pending_jobs'] = counters['moe_prefetch_cpu']['pending'] == 0
            if cfg.get('cpu_handoff_layers', 0):
                phase = counters['moe_prefetch_phase']
                check['bounded_handoff'] = phase['handoff_pinned'] == len(data['requests']) * cfg['cpu_handoff_layers'] * 8
                check['handoff_released'] = phase['handoff_remaining'] == 0 and phase['handoff_pinned'] == phase['handoff_hits'] + phase['handoff_unused']
            if cfg.get('cpu_cyclic_cache', False):
                check['cyclic_cache_active'] = counters['moe_prefetch_cache']['cyclic_evictions'] > 0
            if cfg.get('cpu_ssd_aware', False):
                cache_policy = counters['moe_prefetch_cache']
                check['ssd_model_active'] = (cache_policy['ssd_reads'] > 0 and
                        cache_policy['ssd_decisions'] > 0 and cache_policy['ssd_service_us'] > 0)
        invariants[name] = check
    pooled = {}
    for data in results.values():
        if not data['status']['correctness']:
            pooled.setdefault(data['status']['mode'], []).extend(data['requests'])
    cross_batch = {}
    reference_run = next((v for v in results.values() if not v['status']['correctness']
                          and v['status']['mode'] == 'cpu'), None)
    if reference_run:
        reference = {r['id']: r['greedy_tokens'] for r in reference_run['requests']}
        for name, data in results.items():
            if data['status']['correctness'] or data['config']['batch'] == reference_run['config']['batch']:
                continue
            cross_batch[name] = {r['id']: [dict(step=i, reference=a, actual=b)
                for i,(a,b) in enumerate(zip(reference[r['id']], r['greedy_tokens'])) if a != b]
                for r in data['requests']}
    output = dict(runs=results, pooled_metrics={mode: summarize(rows) for mode, rows in pooled.items()},
        logits_identical=checks, timing_tokens_identical=token_checks,
        cross_batch_token_differences=cross_batch,
        invariants=invariants,
        limitations=['Small fixed request set; repeated runs are not independent workloads. TTFT P99 is exploratory.',
                     'Correctness and performance are separate. No global page-cache drop.',
                     'All runs use P2 zero-copy, 8128 MiB expert cache and 64 MiB predictor reserve.'])
    write(WORK/'report.json', output)
    print(json.dumps(dict(logits_identical=checks, runs={k:v['metrics'] for k,v in results.items()}), indent=2))
    if any(not passed for group in (checks, token_checks, invariants)
           for check in group.values() for passed in check.values()):
        raise SystemExit('Correctness or runtime invariant check failed; see report.json')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=['correctness', 'timing', 'report'])
    parser.add_argument('--modes', nargs='+', default=['none', 'bguf', 'cpu'])
    parser.add_argument('--rounds', type=int, default=3)
    parser.add_argument('--start-round', type=int, default=0)
    parser.add_argument('--series', default='')
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--work', type=Path, default=WORK)
    parser.add_argument('--input', type=Path)
    parser.add_argument('--draft-model', type=Path)
    args = parser.parse_args()
    ROOT, WORK, DRAFT_MODEL = args.root, args.work, args.draft_model
    INPUT = args.input
    if args.series:
        ROOT /= args.series
        WORK /= args.series
    ROOT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    if args.phase == 'correctness':
        for mode in args.modes:
            run(mode, 'correctness-'+mode, True)
    elif args.phase == 'timing':
        rng = random.Random(20261102)
        for round_id in range(args.start_round, args.start_round + args.rounds):
            order = list(args.modes)
            rng.shuffle(order)
            for mode in order:
                run(mode, 'timing-%s-r%d' % (mode, round_id), False)
    report()
