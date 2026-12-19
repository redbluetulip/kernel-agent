"""Small deterministic evidence-integrity check; no model or GPU requests."""
import contextlib, io, json, os, tempfile
from pathlib import Path
from atrex_trial_capture import identity, run_capture

with tempfile.TemporaryDirectory() as directory:
    root=Path(directory);ws=root/'worker';ws.mkdir()
    (ws/'.atrex_long_horizon').mkdir();(ws/'.atrex_long_horizon/journal.json').write_text('{}')
    (ws/'kernel.py').write_text('x = 1\n')
    first=identity(ws/'kernel.py')
    (ws/'kernel.py').write_text('# whitespace-only edit\nx=1\n')
    assert identity(ws/'kernel.py')==first
    os.environ['ATREX_TRIAL_AUDIT_ROOT']=str(root)
    os.environ['ATREX_TRIAL_AUDIT_LANE']='test'
    def fake(argv):
        print('[test_kernel] RESULT_JSON={"all_pass": false, "failures": ["compile error"]}')
        return 1
    stream=io.StringIO()
    with contextlib.redirect_stdout(stream):
        assert run_capture(fake,['--workspace',str(ws),'--kind','run','--','python','test_kernel.py'])==1
    rows=list((root/'captures/test').glob('*/result.json'))
    assert len(rows)==1
    row=json.loads(rows[0].read_text())
    assert row['episode_worker'] and row['is_evaluation']
    assert row['result']['all_pass'] is False and row['exit_code']==1
    assert row['source_unchanged_during_command']
    assert (rows[0].parent/'stdout.log').read_text()==stream.getvalue()
    assert (rows[0].parent/'kernel.py').read_bytes()==(ws/'kernel.py').read_bytes()
    old_cwd=os.getcwd()
    try:
        os.chdir(ws)
        with contextlib.redirect_stdout(io.StringIO()):
            assert run_capture(fake,['--kind','run','--','python','test_kernel.py'])==1
    finally:os.chdir(old_cwd)
    assert len(list((root/'captures/test').glob('*/request.json')))==2
print('PASS: exact stdout/source retention, failed evaluation retained, worker scope, AST deduplication')
