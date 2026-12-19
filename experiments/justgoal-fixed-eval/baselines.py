"""Qualified performance references, separate from correctness oracles."""
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parent
def select(task,shape):
    entry=json.loads((ROOT/'baseline-selection.json').read_text())['tasks'][task][shape]
    if task=='gdn_fwd':
        from baselines_gdn import BASELINES
        fn=BASELINES[entry['name']]
    else:
        from baselines_dsa import get
        fn=get(entry['name'])
    return fn,entry
