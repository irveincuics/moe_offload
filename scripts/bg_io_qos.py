"""Managed background reader. Each in-flight read owns an aligned anonymous page range."""
import argparse
import concurrent.futures as futures
import json
import mmap
import os
import random
import signal
import struct
import time

def run(args):
    size = 1 << 20
    fd = os.open(args.file, os.O_RDONLY | os.O_DIRECT)
    pages = [mmap.mmap(-1, size) for _ in range(16)]
    blocks = os.fstat(fd).st_size // size
    rng = random.Random(1203)
    state = None
    if args.shm:
        with open(args.shm, 'r+b') as f:
            state = mmap.mmap(f.fileno(), 64, access=mmap.ACCESS_READ)
    running = True
    started = time.monotonic()
    completed = 0
    peak = 0
    throttles = 0

    def stop(*_):
        nonlocal running
        running = False

    def measure(*_):
        nonlocal started, completed, throttles, peak
        started = time.monotonic()
        completed = throttles = peak = 0

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGUSR1, measure)
    free = list(range(16))
    pending = {}
    with futures.ThreadPoolExecutor(max_workers=16) as pool:
        while running:
            throttled = False
            while free and running:
                if state is not None:
                    active, service = struct.unpack_from('=ii', state)
                    throttled = active > 0 or service > 3200
                if throttled and pending:
                    break
                if throttled:
                    throttles += 1
                    time.sleep(.0005)
                slot = free.pop()
                future = pool.submit(os.preadv, fd, [pages[slot]], rng.randrange(blocks)*size)
                pending[future] = slot
                peak = max(peak, len(pending))
            if pending:
                done, _ = futures.wait(pending, return_when=futures.FIRST_COMPLETED)
                for f in done:
                    if f.result() != size:
                        raise IOError('short O_DIRECT background read')
                    completed += size
                    free.append(pending.pop(f))
        elapsed = time.monotonic()-started
    print(json.dumps(dict(read_bytes=completed, seconds=elapsed, MB_s=completed/elapsed/1e6,
                          peak_inflight=peak, throttled_submissions=throttles)))
    os.close(fd)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('file')
    parser.add_argument('--shm')
    run(parser.parse_args())
