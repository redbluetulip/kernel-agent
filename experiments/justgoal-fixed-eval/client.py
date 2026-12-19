"""Agent-facing interface: no references or fixed search strategy."""
import argparse,json,urllib.request
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('mode',choices=['evaluate','profile']);p.add_argument('candidate',nargs='?',default='candidate');p.add_argument('--shape');a=p.parse_args()
port=int((Path(__file__).parent/'evaluator-port.txt').read_text())
request=urllib.request.Request(f'http://127.0.0.1:{port}/{a.mode}',data=json.dumps({'candidate':a.candidate,'shape':a.shape}).encode(),headers={'Content-Type':'application/json'})
opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
# GPU queue wait is separate from the evaluator's own 600 s timeout.
# The campaign wall clock/interrupt policy remains the outer bound.
with opener.open(request,timeout=86400) as response:print(json.dumps(json.load(response),indent=2))
