"""Sustained warmup and adaptive CUDA graph duration to reduce DVFS/host-gap bias."""
import time,math
import torch


def build(fn,x,calls):
    g=torch.cuda.CUDAGraph();stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        with torch.cuda.graph(g,stream=stream):
            for _ in range(calls): y=fn(**x)
    torch.cuda.current_stream().wait_stream(stream);torch.cuda.synchronize()
    return g,y


def warm(g,seconds=.10):
    start=time.monotonic();count=0
    while time.monotonic()-start<seconds:
        g.replay();torch.cuda.synchronize();count+=1
    return dict(warmup_wall_seconds=time.monotonic()-start,warmup_replays=count)


def graph(fn,x):
    for _ in range(3):fn(**x)
    torch.cuda.synchronize()
    probe,y=build(fn,x,8);warm(probe,.08)
    a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    a.record();probe.replay();b.record();b.synchronize()
    us=max(a.elapsed_time(b)*1000/8,.1)
    calls=max(1,min(256,math.ceil(2000/us)))
    del probe,y
    g,y=build(fn,x,calls)
    return g,y,calls
