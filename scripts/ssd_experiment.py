#!/usr/bin/env python3
"""Matched real-model screens; run inside the existing moe-llama-dev container."""
import argparse
import sys
import os
import struct
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
import re
import signal
import subprocess
import time


def save(path, data):
    path.write_text(json.dumps(data, indent=2) + '\n')


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def pct(values, p):
    return sorted(values)[max(0, math.ceil(len(values) * p) - 1)]


def metrics(rows):
    tokens = [t for r in rows for t in r['token_ms']]
    steady = [t for r in rows for t in r['token_ms'][1:]]
    return dict(requests=len(rows), intervals=len(tokens), ttft_ms=sum(r['ttft_ms'] for r in rows)/len(rows),
                tpot_ms=sum(tokens)/len(tokens), p99_ms=pct(tokens,.99),
                steady_tpot_ms=sum(steady)/len(steady), steady_p99_ms=pct(steady,.99),
                first_decode_ms=sum(r['token_ms'][0] for r in rows)/len(rows),
                decode_tok_s=1000*len(tokens)/sum(tokens),
                output_tok_s=1000*sum(r['generated_tokens'] for r in rows)/sum(r['wall_ms'] for r in rows),
                peak_rss_kib=max(r['peak_process_rss_kib'] for r in rows))


def observation(out):
    layers=[]
    ios=[]
    for path in out.glob('*/layers.csv'):
        for row in csv.DictReader(path.open()):
            layers.append({k:int(v) for k,v in row.items()})
    for path in out.glob('*/layers.csv.io.csv'):
        for row in csv.DictReader(path.open()):
            ios.append({k:int(v) for k,v in row.items()})
    groups={}
    for row in layers:
        phase='prefill' if row['step'] < 0 else 'first_decode' if row['step']==0 else 'decode'
        n=row['queued']+row['reading']+row['missing']
        group=groups.setdefault(phase,{}).setdefault(str(n),dict(count=0,wait_us=0,waits=[],missing=0,split=0))
        group['count']+=1
        group['wait_us']+=row['wait_us']
        group['waits'].append(row['wait_us'])
        group['missing']+=row['missing']
        group['split']+=row['split']
    for phase in groups.values():
        for g in phase.values():
            g['wait_p99_us']=pct(g.pop('waits'),.99)
            g['wait_mean_us']=g['wait_us']/g['count']
    io={}
    for row in ios:
        phase='prefill' if row['step']<0 else 'decode'
        g=io.setdefault(phase,dict(count=0,bytes=0,queue_us=0,call_us=0))
        g['count']+=1; g['bytes']+=row['bytes']
        g['queue_us']+=row['begin_us']-row['enqueue_us']
        g['call_us']+=row['end_us']-row['begin_us']
    return dict(layers=groups,io=io)


def run(args):
    root=Path('/ssd/test')/('prefetch-'+args.direction+'-20261203')/args.campaign
    root.mkdir(parents=True,exist_ok=False)
    source=Path(__file__).resolve().parent.parent
    cfg0=json.loads((source/'scripts/cpu_phase2_prefetch_recommended.json').read_text())
    dataset=Path('/ssd/datasets/frozen/expanded-22-sequences.json')
    records=json.loads(dataset.read_text())['requests']
    indices=[0,3,6,9] if args.dataset=='dev' else [1,4,7,10,12,14,18,21]
    requests=[dict(records[i]) for i in indices]
    if args.steps:
        for r in requests: r['continuation_tokens']=r['continuation_tokens'][:args.steps]
    input_path=Path('/ssd/datasets/experiments/prefetch-20261203')/(args.direction+'-'+args.campaign+'.json')
    input_path.parent.mkdir(parents=True,exist_ok=True)
    save(input_path,{'requests':requests})
    binary=Path('/ssd/test')/('prefetch-'+args.direction+'-20261203')/'build/bin/llama-moe-m0'
    libs={p.name:sha(p) for p in binary.parent.glob('*.so')}
    source_files=['llama.cpp/ggml/src/ggml-backend.cpp','llama.cpp/ggml/src/ggml-cuda/mmf.cuh',
                  'llama.cpp/tools/moe-m0/moe-m0.cpp','scripts/cpu_phase2_prefetch_recommended.json',
                  'scripts/ssd_experiment.py','scripts/check_ssd_logits.py']
    if args.direction=='io': source_files+=['llama.cpp/ggml/src/ggml-moe-exp1.h','scripts/bg_io_qos.py']
    sources={name:sha(source/name) for name in source_files}
    changes={}
    if args.direction=='io':
        for q in (1,2,4,8): changes['q'+str(q)]={'workers':8,'decode_io_limit':q,'prefill_io_limit':4}
        changes['adaptive']={'workers':8,'decode_io_limit':4,'prefill_io_limit':4,'io_policy':1}
        changes['original']={'workers':4}
        for mode,policy in [('eta_drop',2),('eta_edf',3),('eta_guard',4)]:
            changes[mode]={'workers':4,'io_policy':policy}
        changes['p1_slab']={'workers':4,'slab_pool':True}
        changes['p12_wc_edf']={'workers':4,'slab_pool':True,'wc_spec_max':2}
        changes['p123_all']={'workers':4,'slab_pool':True,'wc_spec_max':2,'burst_prefetch':True,'evict_protect':True,'cpu_decode_prefetch_slots':12,'cpu_ssd_max_slots':12}
        compressed='/ssd/test/prefetch-io-20261203/weights/Qwen3-30B-A3B-BF16.experts.exp1'
        changes['opt_a']=dict(changes['p123_all'],compressed_pack=compressed)
        changes['opt_ab1']=dict(changes['opt_a'],contention_defense=True)
        changes['ab1_full']=changes['opt_ab1']
        changes['p13_burst']={'workers':4,'slab_pool':True,'wc_spec_max':0,'burst_prefetch':True,'evict_protect':True,'cpu_decode_prefetch_slots':12,'cpu_ssd_max_slots':12}
        changes['p13_burst_edf1']={'workers':4,'slab_pool':True,'wc_spec_max':1,'burst_prefetch':True,'evict_protect':True,'cpu_decode_prefetch_slots':12,'cpu_ssd_max_slots':12}
    else:
        changes={'baseline':{'ready_split':0},'split_wait':{'ready_split':1},'split_overlap':{'ready_split':2}}
    for mode in args.modes.split(','): assert mode in changes, mode
    order=[]
    for repeat in range(args.rounds):
        items=[(mode,pressure) for mode in args.modes.split(',') for pressure in args.pressures.split(',')]
        random.Random(1203+repeat).shuffle(items)
        order.extend((repeat,mode,pressure) for mode,pressure in items)
    save(root/'manifest.json',dict(base_commit='4778ef8',args=vars(args),binary=str(binary),binary_sha256=sha(binary),
         started_utc=datetime.now(timezone.utc).isoformat(),sources=sources,
         libraries=libs,input=str(input_path),input_sha256=sha(input_path),order=order,
         note='No global cache drop. Per-request fresh context. P99 from a screening sample, not an SLA claim.'))
    results={}
    for repeat,mode,pressure in order:
        name=f'r{repeat}-{mode}-{pressure}'
        cfg=dict(cfg0,output=str(root/name),input=str(input_path),observe_layers=not args.no_observe,
                 save_logits=args.correctness,diagnostic=False,verify_weights=False)
        cfg.update(changes[mode])
        managed=pressure in ('unmanaged_bg16','qos_bg16')
        if managed:
            cfg['qos_shm']='/dev/shm/moe_io_qos'
            with open(cfg['qos_shm'],'wb') as state:
                state.write(struct.pack('=iii',0,2600,0).ljust(64,b'\0'))
        if mode in ('opt_a','opt_ab1','ab1_full') or args.campaign.startswith('breakthrough-'):
            assert args.no_observe
            while True:
                gpu=int(subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu','--format=csv,noheader,nounits'],text=True).strip())
                procs=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
                if gpu<=10 and not procs: break
                print('Waiting for idle GPU:',gpu,procs,flush=True)
                time.sleep(30)
        save(root/(name+'.json'),cfg)
        stress=None
        stresslog=None
        if managed:
            stresslog=(root/(name+'.background.json')).open('w')
            cmd=[sys.executable,str(source/'scripts/bg_io_qos.py'),cfg['pack']]
            if pressure=='qos_bg16': cmd.extend(['--shm',cfg['qos_shm']])
            stress=subprocess.Popen(cmd,stdout=stresslog,stderr=subprocess.PIPE)
            time.sleep(2)
            if stress.poll() is not None: raise RuntimeError(stress.stderr.read().decode())
            stress.send_signal(signal.SIGUSR1)
        elif pressure!='none':
            assert pressure in ('qd4','qd16')
            stresslog=(root/(name+'.fio.json')).open('w')
            stress=subprocess.Popen(['fio','--name=background','--filename='+cfg['pack'],'--readonly',
                  '--rw=randread','--bs=1m','--ioengine=libaio','--direct=1','--iodepth='+pressure[2:],
                  '--time_based=1','--runtime=3600','--randrepeat=1','--randseed=1203',
                  '--group_reporting=1','--output-format=json'],stdout=stresslog,stderr=subprocess.PIPE)
            time.sleep(2)
            if stress.poll() is not None: raise RuntimeError(stress.stderr.read().decode())
        print('START',name,flush=True)
        start=time.monotonic()
        try:
            with (root/(name+'.log')).open('w') as log:
                proc=subprocess.run([str(binary),str(root/(name+'.json'))],stdout=log,stderr=subprocess.STDOUT)
        finally:
            if stress:
                stress.send_signal(signal.SIGINT)
                _,err=stress.communicate(timeout=30)
                stresslog.close()
                if managed and stress.returncode: raise RuntimeError(err.decode())
                save(root/(name+'.fio-status.json'),dict(returncode=stress.returncode,stderr=err.decode()))
        if proc.returncode:
            print((root/(name+'.log')).read_text()[-5000:],flush=True)
            raise RuntimeError(f'{name}: {proc.returncode}')
        cache_logs=[line for line in (root/(name+'.log')).read_text().splitlines() if line.startswith('ssd_moe_cache:')]
        assert len(cache_logs)==len(requests)
        for line in cache_logs:
            for field in ('fallbacks','host_bounce_bytes','zero_copy_fallbacks'):
                assert int(re.search(r'(?<![a-z_])'+field+r'=(\d+)',line).group(1))==0, line
            assert re.search(r' direct_reads=(\d+)',line)[1]==re.search(r' packed_reads=(\d+)',line)[1]
        if cfg.get('compressed_pack'):
            log=(root/(name+'.log')).read_text()
            compressed=[int(x) for x in re.findall(r'moe_opt: comp_reads=(\d+)',log)]
            assert compressed==[int(re.search(r' packed_reads=(\d+)',line)[1]) for line in cache_logs] and min(compressed)>0
        rows=json.loads((root/name/'metrics.json').read_text())
        result=dict(mode=mode,pressure=pressure,repeat=repeat,elapsed_s=time.monotonic()-start,
                    metrics=metrics(rows),observation=observation(root/name))
        results[name]=result
        save(root/'report.json',results)
        print('DONE',name,json.dumps(result['metrics']),flush=True)
    if args.correctness:
        from check_ssd_logits import compare
        checks=compare(root)
        save(root/'correctness.json',checks)
        assert all(row['exact'] for mode in checks.values() for row in mode.values())
    print('REPORT',root/'report.json',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--direction',choices=['burst','io'],required=True)
    p.add_argument('--campaign',required=True)
    p.add_argument('--modes',required=True)
    p.add_argument('--pressures',default='none')
    p.add_argument('--rounds',type=int,default=1)
    p.add_argument('--dataset',choices=['dev','holdout'],default='dev')
    p.add_argument('--steps',type=int,default=0)
    p.add_argument('--correctness',action='store_true')
    p.add_argument('--no-observe',action='store_true')
    run(p.parse_args())
