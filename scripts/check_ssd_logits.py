#!/usr/bin/env python3
"""Compare complete normal-path logits for a completed correctness campaign."""
from array import array
import argparse
import json
from pathlib import Path


def compare(root):
    report=json.loads((root/'report.json').read_text())
    reference=root/next(iter(report))
    requests=json.loads((reference/'metrics.json').read_text())
    checks={}
    for name in report:
        checks[name]={}
        for req in requests:
            a=(reference/req['id']/'logits.f32').read_bytes()
            b=(root/name/req['id']/'logits.f32').read_bytes()
            assert len(a)==len(b)==req['n_vocab']*req['generated_tokens']*4 and a
            delta=0.0 if a==b else max(abs(x-y) for x,y in zip(array('f',a),array('f',b)))
            checks[name][req['id']]=dict(exact=a==b,max_abs=delta)
    return checks


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('campaign',type=Path)
    p.add_argument('--output',type=Path)
    args=p.parse_args()
    checks=compare(args.campaign)
    (args.output or args.campaign/'correctness.json').write_text(json.dumps(checks,indent=2)+'\n')
    exact=all(row['exact'] for mode in checks.values() for row in mode.values())
    print('All complete logits exactly match:',exact)
    assert exact
