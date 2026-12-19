"""Boundaries that matter for a long unattended comparison; no GPU/model calls."""
import importlib.util,json,tempfile
from pathlib import Path
spec=importlib.util.spec_from_file_location('pilot',Path(__file__).with_name('run_experiment.py'))
p=importlib.util.module_from_spec(spec);spec.loader.exec_module(p)
with tempfile.TemporaryDirectory() as temp:
    p.ROOT=Path(temp)/'run';p.PRIVATE=Path(temp)/'private'
    session=p.PRIVATE/'atrex_full/sessions/2026/10/22/session.jsonl'
    session.parent.mkdir(parents=True)
    rows=[{'type':'turn_context','payload':{'model':'gpt-6-luna','effort':'medium'}},
          {'type':'event_msg','payload':{'type':'token_count','info':{'total_token_usage':{'input_tokens':100,'cached_input_tokens':80,'output_tokens':5}}}},
          {'type':'event_msg','payload':{'type':'token_count','info':{'total_token_usage':{'input_tokens':300,'cached_input_tokens':240,'output_tokens':12}}}}]
    session.write_text('\n'.join(json.dumps(r) for r in rows)+'\n')
    assert p.usage('atrex_full')['budget_tokens']==72,'Must use last cumulative usage, not sum event snapshots'
    rows[0]['payload']['effort']='high';session.write_text('\n'.join(json.dumps(r) for r in rows)+'\n')
    try:p.usage('atrex_full');raise AssertionError('Model drift accepted')
    except RuntimeError:pass
    cmd=p.command(Path(temp),11)
    assert cmd[cmd.index('--token-budget')+1]=='0'
    assert cmd[cmd.index('--fast-episodes')+1]=='0'
    assert cmd[cmd.index('--optimization-mode')+1]=='production'
    assert cmd[cmd.index('--max-iters')+1]=='11'
    assert p.parse_result('[test_kernel] RESULT_JSON={"all_pass": false}')=={'all_pass':False}
print('PASS: cumulative token budget, model consistency, full mode, and failed-candidate parsing')
