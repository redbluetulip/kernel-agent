"""Codex port of the public KDA manual-plan workflow.

The outer run controller owns elapsed budget, evaluator requests and final selection.
This driver owns staged access, the single Codex conversation and KDA decision records.
"""
if __name__ == "__main__":
    raise SystemExit("Archived experiment. Live deployment is not included. See experiments/SCRIPTS.md.")


import argparse
import csv
import ctypes
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import queue
import signal
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
WSL_ROOT = Path('/path/to/runtime/experiments/open-kernel-agents/kda')
STUDY = ROOT.parents[1] / 'shape-harness-vs-serial'
MODEL, EFFORT, PROVIDER = 'gpt-6-astra', 'medium', 'openai'

def permission_filesystem(workspace):
    raise RuntimeError('Private sandbox configuration is not distributed')



UPSTREAM_COMMIT = 'acdd79343c5e9d0c7cb96289f26fd3f1051ce785'
PROMPT_HASH = '0ccd7f7c2a8a09bc1eaca287eb3c0026a99db7033a1a032d50c17f8cff96d038'
PLAN_PROFILE = 'kda-plan'
BUILD_PROFILE = 'kda-implementation'
SESSIONS = '/session-home/codex-home/sessions'
SKILLS = '/kda-skills'
SKILL_NAMES = ('KernelWiki', 'ncu-report-skill')
SOURCE_PROMPT = Path('upstream/kda/prompts/basic-flow.md')
AUTH_DEFAULT = WSL_ROOT / 'auth'
FORMAL_AUTH_SECONDS = 3 * 7200 + 900
FYP_WSL_ROOT = WSL_ROOT.parent.parent / 'expert-baseline-comparison/kda'


def load_prompt():
    # Checkout settings can render LF as CRLF on Windows. The pin covers the Git blob.
    raw = (ROOT / SOURCE_PROMPT).read_bytes().replace(b'\r\n', b'\n')
    if hashlib.sha256(raw).hexdigest() != PROMPT_HASH:
        raise RuntimeError('KDA starter prompt differs from the pinned upstream blob')
    return raw.decode('utf-8')


def skills_view():
    view = ROOT / 'agent-skills'
    if view.is_symlink() or not view.is_dir():
        raise RuntimeError('The prepared agent-visible KDA skill view is missing')
    if any(not (view / name / 'SKILL.md').is_file() for name in SKILL_NAMES):
        raise RuntimeError('KernelWiki and NCU skill entries are required in the filtered view')
    paths = list(view.rglob('*'))
    if any(path.is_symlink() or '.git' in path.parts or (not path.is_file() and not path.is_dir()) for path in paths):
        raise RuntimeError('Unexpected link or Git metadata in the agent-visible skill view')
    expected = json.loads((ROOT / 'agent-skill-files.json').read_text(encoding='utf-8'))
    actual = {path.relative_to(view).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
              for path in paths if path.is_file()}
    expected_directories = {parent.as_posix() for name in expected for parent in PurePosixPath(name).parents
                            if parent != PurePosixPath('.')}
    actual_directories = {path.relative_to(view).as_posix() for path in paths if path.is_dir()}
    if actual != expected or actual_directories != expected_directories:
        raise RuntimeError('The agent-visible skill inventory or content differs from its frozen record')
    return view


def render_prompt(task):
    contract = {
        '<fill in>': task['name'],
        '<fill in the user-facing goal>': task['description'],
        '<fill in required behavior, tolerances, or invariants>':
            'Apply every input/output signature, dtype, invariant and tolerance in task.json. Every workload UUID in every Shape must pass.',
        '<fill in measurable target if any>':
            'Maximize the frozen score, a geometric mean over workloads within each Shape and then over equally weighted Shapes.',
        '<fill in languages, libraries, APIs, or constraints>':
            'Implement run(**named_inputs) in candidate/candidate.py from scratch. Follow task.json and toolchain.md. '
            'No direct GPU, reference/baseline source or external solutions. The only available domain aids are the '
            'filtered native KernelWiki and NCU skills at /kda-skills. Read the tool skill before using corresponding evidence.',
        '<fill in the command that proves correctness>':
            '`python evaluate.py` validates the full set. `python evaluate.py check --shape SHAPE [--workload UUID]` is diagnostic only.',
        '<fill in the command that measures the target, if different>':
            '`python evaluate.py` validates and measures the full set. `python evaluate.py profile --shape SHAPE` is optional diagnostics.',
        '<fill in what must be true before a candidate is accepted>':
            'Complete a successful full workload evaluation before the active deadline. Use its target metric and correctness evidence. '
            'Document a keep, revise or reject decision for every full candidate evaluation. A measured speed target is a milestone.',
    }
    prompt = load_prompt()
    for original, replacement in contract.items():
        if prompt.count(original) != 1:
            raise RuntimeError('Unexpected KDA template placeholder')
        prompt = prompt.replace(original, replacement)
    return prompt


def phase_prompt(phase, task, outstanding):
    if phase == 'draft':
        return (render_prompt(task) + '\n\nStart with the draft phase only. Read task.json, toolchain.md and '
                'the relevant allowed skill notes. Because initialization is from scratch, use the baseline '
                'behavior and frozen reference measurements described by task.json. Write docs/draft.md '
                'with the upstream plan draft requirements and stop this turn. Do not write implementation code '
                'or submit evaluation requests during planning.')
    if phase == 'plan':
        return ('Convert docs/draft.md into the executable work plan in docs/plan.md using the public KDA manual '
                'planning path. Include ordered items with candidate hypotheses, full correctness/performance '
                'commands and explicit evidence for keep, revise or reject. Stop this turn after writing docs/plan.md. '
                'Implementation and evaluation are enabled only after both plan files exist.')
    pending = ('\nRecord decisions for these currently unrecorded full-evaluation IDs before editing a new candidate. '
               + ', '.join(outstanding)) if outstanding else ''
    return ('Follow docs/plan.md and run one evidence-driven KDA implementation iteration. Choose a candidate '
            'direction and its parent from the measured evidence, or start from scratch if there is no applicable '
            'parent. After a meaningful implementation, use python evaluate.py; only a full evaluation qualifies. '
            'Use quick checks and profiling through evaluate.py for diagnosis. Inspect benchmark.csv and candidates.jsonl '
            'if present. Append one JSON object per full evaluation to docs/decisions.jsonl with evaluation_id, '
            'candidate_id, parent_candidate_id (string or null), decision (keep, revise or reject) and a concrete '
            'reason based on correctness and the measured target. Keep a rejected attempt visible in the decision log. '
            'For unsuccessful evaluated source, use c- followed by the returned source_sha256 as its workflow candidate ID. '
            'Use the current full evaluation response for new records and preserve earlier decisions. '
            'A keep requires full correctness and a score at least as high as a cited eligible parent, or the '
            'frozen reference score of zero when there is no eligible parent. Preserve the run-wide '
            'contract and continue to another iteration after this turn. Read search-budget.json for '
            'remaining effective seconds. If there is too little time for another implementation and full evaluation, '
            'preserve the qualified candidate and write docs/budget-closeout.md with the evidence and time estimate. '
            'For a concrete unresolved implementation blocker, write docs/blockers.md with the evidence and remaining work. '
            'Use only the applicable stop file and end the turn.' + pending)


def access_config(workspace, *, effort=EFFORT):
    filesystem = permission_filesystem(workspace)
    filesystem.update({str(workspace / 'docs'): 'write', SKILLS: 'read', SESSIONS: 'deny'})
    implementation = {**filesystem, str(workspace / 'candidate'): 'write',
                      str(workspace / '.harness-ipc'): 'write',
                      str(workspace / 'docs/draft.md'): 'read', str(workspace / 'docs/plan.md'): 'read'}
    return {
        'model_provider': PROVIDER, 'model_reasoning_effort': effort, 'project_doc_max_bytes': 0,
        'web_search': 'disabled', 'features.multi_agent': False, 'features.goals': False,
        'features.memories': False, 'memories.use_memories': False, 'features.apps': False,
        'features.plugins': False, 'features.hooks': False, 'skills.include_instructions': False,
        'default_permissions': PLAN_PROFILE,
        'permissions': {name: {'filesystem': fs, 'network': {'enabled': False}}
                        for name, fs in ((PLAN_PROFILE, filesystem), (BUILD_PROFILE, implementation))},
        'shell_environment_policy': {'inherit': 'core', 'include_only': ['PATH', 'HOME', 'LANG', 'LC_*', 'TMPDIR']},
    }


def launch_app_server(workspace, runtime, auth_home):
    raise RuntimeError("Historical live transport omitted from the public archive")


def guard_parent(expected_pid):
    pr_set_pdeathsig = 1
    libc = ctypes.CDLL(None, use_errno=True)
    if expected_pid is None or os.getppid() != expected_pid:
        raise RuntimeError('Trusted KDA workflow driver has exited')
    if libc.prctl(pr_set_pdeathsig, signal.SIGKILL, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), 'Unable to tie app-server lifespan to KDA driver')
    if os.getppid() != expected_pid:
        raise RuntimeError('Trusted KDA workflow driver exited during startup')


def require_directory(path):
    if path.is_symlink() or not path.is_dir():
        raise RuntimeError(f'Expected regular directory {path.name}')


def artifact(path):
    return not path.is_symlink() and path.is_file() and bool(path.read_text(encoding='utf-8').strip())


def decisions(workspace):
    path = workspace / 'docs/decisions.jsonl'
    if not os.path.lexists(path):
        return {}
    if path.is_symlink() or not path.is_file():
        raise RuntimeError('Workflow decision log must be a regular file')
    records = {}
    for line in path.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        entry = json.loads(line)
        if (entry['decision'] not in {'keep', 'revise', 'reject'} or not entry['reason'].strip()
                or not isinstance(entry['candidate_id'], str) or not entry['candidate_id']
                or not isinstance(entry['evaluation_id'], str) or not entry['evaluation_id']
                or not isinstance(entry['parent_candidate_id'], (str, type(None)))):
            raise RuntimeError('Invalid KDA decision record')
        if entry['evaluation_id'] in records:
            raise RuntimeError('Duplicate evaluation ID in KDA decision log')
        records[entry['evaluation_id']] = entry
    return records


def trusted_results(workspace):
    rows = {}
    for path in sorted((workspace.parent / 'measurements').glob('*/verdict.json')):
        raw = json.loads(path.read_text(encoding='utf-8'))
        if raw['operation'] != 'evaluate':
            continue
        ident = raw['evaluation_id']
        if ident != path.parent.name:
            raise RuntimeError('Trusted evaluation identity differs from its evidence directory')
        candidate = 'c-' + raw['source_sha256']
        if raw.get('candidate_id') not in (None, candidate):
            raise RuntimeError('Trusted evaluation source and candidate identity disagree')
        rows[ident] = {
            'evaluation_id': ident, 'candidate_id': candidate, 'all_pass': raw['all_pass'],
            'eligible': raw.get('candidate_id') is not None, 'status': raw['status'],
            'active_seconds': raw['active_seconds'], 'log_score': raw.get('log_score'),
            'source_sha256': raw['source_sha256'],
        }
    return dict(sorted(rows.items(), key=lambda item: (item[1]['active_seconds'], item[0])))


def reconcile(records, earlier, results):
    if any(records.get(ident) != row for ident, row in earlier.items()):
        raise RuntimeError('Previously recorded KDA decisions changed')
    if not records.keys() <= results.keys():
        raise RuntimeError('KDA decision references an unknown evaluation')
    candidates = {}
    lineage = {}
    for ident, evaluated in results.items():
        candidate = evaluated['candidate_id']
        record = records.get(ident)
        if record is not None and record['candidate_id'] != candidate:
            raise RuntimeError('KDA decision references an unknown evaluation or mismatched source')
        if record is not None:
            parent = record['parent_candidate_id']
            first_decision = candidate not in lineage
            if not first_decision:
                original = lineage[candidate]
                if parent not in (candidate, original):
                    raise RuntimeError('KDA remeasurement changed the candidate parent')
                parent = original
            if parent is not None and (parent == candidate or parent not in candidates):
                raise RuntimeError('KDA decision parent must be a distinct previously evaluated candidate')
            lineage.setdefault(candidate, parent)
            if record['decision'] == 'keep':
                if not evaluated['eligible']:
                    raise RuntimeError('KDA keep decision has no eligible full-workload evidence')
                parent_score = candidates.get(parent)
                if (first_decision or candidates.get(candidate) is None) and evaluated['log_score'] < (
                        parent_score if parent_score is not None else 0.0):
                    raise RuntimeError('KDA keep decision regresses the qualified parent or frozen reference score')
        prior = candidates.get(candidate)
        score = evaluated['log_score']
        if candidate not in candidates or (score is not None and (prior is None or score > prior)):
            candidates[candidate] = score
    return [ident for ident in results if ident not in records]


def publish_results(workspace, rows, records):
    fields = ('evaluation_id', 'candidate_id', 'all_pass', 'eligible', 'status', 'active_seconds',
              'log_score', 'source_sha256')
    benchmark = workspace / 'benchmark.csv'
    candidates = workspace / 'candidates.jsonl'
    pending_benchmark = benchmark.with_suffix('.csv.tmp')
    pending_candidates = candidates.with_suffix('.jsonl.tmp')
    if any(path.is_symlink() for path in (benchmark, candidates, pending_benchmark, pending_candidates)):
        raise RuntimeError('Evidence output cannot be a symbolic link')
    with pending_benchmark.open('w', encoding='utf-8', newline='') as table:
        writer = csv.DictWriter(table, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows.values())
    with pending_candidates.open('w', encoding='utf-8') as ledger:
        parents = {}
        for ident, row in rows.items():
            record = records.get(ident)
            candidate = row['candidate_id']
            if record is not None:
                parents.setdefault(candidate, record['parent_candidate_id'])
            ledger.write(json.dumps({**row, 'adjudication': record,
                                     'parent_candidate_id': parents.get(candidate)}) + '\n')
    os.replace(pending_benchmark, benchmark)
    os.replace(pending_candidates, candidates)


def check_start_response(response, workspace, *, model=MODEL, effort=EFFORT):
    if (response.get('model'), response.get('modelProvider'), response.get('reasoningEffort')) != (model, PROVIDER, effort):
        raise RuntimeError('Codex started with a different model, provider or effort')
    if response.get('cwd') != str(workspace) or response.get('approvalPolicy') != 'never':
        raise RuntimeError('Codex started with a different workspace or approval policy')
    if ((response.get('sandbox') or {}).get('networkAccess') is not False
            or (response.get('activePermissionProfile') or {}).get('id') != PLAN_PROFILE):
        raise RuntimeError('Codex did not activate the requested restricted permission profile')


def open_thread(app, workspace, saved_id, *, model=MODEL, effort=EFFORT):
    initialized = app.call('initialize', {'clientInfo': {'name': 'kda-public-manual', 'version': '1'},
                                          'capabilities': {'experimentalApi': True}}, 15)
    if initialized.get('codexHome') != '/session-home/codex-home':
        raise RuntimeError('Codex did not use the project-isolated home')
    app.send({'method': 'initialized', 'params': {}})
    params = {'cwd': str(workspace), 'model': model, 'approvalPolicy': 'never', 'permissions': PLAN_PROFILE,
              'config': access_config(workspace, effort=effort)}
    if saved_id is None:
        response = app.call('thread/start', {**params, 'ephemeral': False}, 30)
    else:
        response = app.call('thread/resume', {**params, 'threadId': saved_id}, 30)
    check_start_response(response, workspace, model=model, effort=effort)
    thread_id = response['thread']['id']
    if saved_id is not None and saved_id != thread_id:
        raise RuntimeError('Explicit recovery did not resume the original Codex conversation')
    return thread_id


def run_turn(app, workspace, thread_id, phase, prompt, *, model=MODEL, effort=EFFORT):
    turn = app.call('turn/start', {'threadId': thread_id, 'cwd': str(workspace), 'model': model, 'effort': effort,
                                  'approvalPolicy': 'never', 'permissions': (BUILD_PROFILE if phase == 'implementation' else PLAN_PROFILE),
                                  'input': [{'type': 'text', 'text': prompt}]}, 30)
    turn_id = turn['turn']['id']
    usage = None
    stopped = None
    while stopped is None or time.monotonic() < stopped + 0.3:
        try:
            event = app.event(0.1)
        except queue.Empty:
            continue
        params = event.get('params') or {}
        if params.get('threadId') != thread_id:
            continue
        method = event.get('method')
        if method == 'model/rerouted' and params.get('toModel') != model:
            raise RuntimeError('Codex rerouted the requested model')
        if method == 'thread/tokenUsage/updated' and params.get('turnId') == turn_id:
            usage = (params.get('tokenUsage') or {}).get('total')
        completed = params.get('turn') or {}
        if method == 'turn/completed' and completed.get('id') == turn_id:
            if completed.get('status') != 'completed':
                raise RuntimeError(f'Codex {phase} turn did not complete. See attempt protocol')
            stopped = time.monotonic()
    if usage is None:
        raise RuntimeError('Codex did not emit token usage for the completed turn')
    return {'phase': phase, 'turn_id': turn_id, 'usage': usage}


def write_state(path, state):
    pending = path.with_suffix('.tmp')
    with pending.open('w', encoding='utf-8') as handle:
        json.dump(state, handle, ensure_ascii=False, indent=2)
        handle.write('\n')
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(pending, path)


def workflow_phase(state):
    finished = {record['phase'] for record in state['turns']}
    if 'draft' not in finished:
        return 'draft'
    if 'plan' not in finished:
        return 'plan'
    return 'implementation'


def check_phase_artifact(workspace, phase):
    if phase in ('draft', 'plan') and not artifact(workspace / 'docs' / f'{phase}.md'):
        raise RuntimeError(f'Completed {phase} turn did not produce docs/{phase}.md')
    if phase == 'implementation' and not all(artifact(workspace / 'docs' / f'{name}.md')
                                              for name in ('draft', 'plan')):
        raise RuntimeError('Implementation requires both separate KDA planning artifacts')


def planning_digests(workspace):
    check_phase_artifact(workspace, 'implementation')
    return {name: hashlib.sha256((workspace / 'docs' / f'{name}.md').read_bytes()).hexdigest()
            for name in ('draft', 'plan')}


def implementation_stop(workspace, results):
    closeout = artifact(workspace / 'docs/budget-closeout.md')
    blocked = artifact(workspace / 'docs/blockers.md')
    if closeout and blocked:
        raise RuntimeError('KDA reported conflicting implementation stop dispositions')
    if blocked:
        return 'unresolved_implementation_blocker'
    if closeout:
        if not any(row['eligible'] for row in results.values()):
            raise RuntimeError('KDA budget closeout requires an eligible candidate')
        return 'budget_closeout'
    return None


def run(workspace, runtime, resume, auth_home, *, model=MODEL, effort=EFFORT):
    sys.path.insert(0, str(STUDY / 'runtime'))
    from shape_harness.codex_backend import _AppServer

    task_path = workspace / 'task.json'
    task = json.loads(task_path.read_text(encoding='utf-8'))
    render_prompt(task)
    skills_view()
    for path in (workspace / 'candidate', workspace / '.harness-ipc'):
        require_directory(path)
    (workspace / 'docs').mkdir(exist_ok=True)
    require_directory(workspace / 'docs')
    runtime.mkdir(mode=0o700, exist_ok=True)
    require_directory(runtime)
    state_path = runtime / 'workflow.json'
    settings = {'model': model, 'effort': effort}
    if state_path.exists() != resume:
        raise RuntimeError('Existing KDA conversation requires explicit --resume, which must reference a real prior run')
    if resume:
        state = json.loads(state_path.read_text(encoding='utf-8'))
        if state['workspace'] != str(workspace) or state['task_sha256'] != hashlib.sha256(task_path.read_bytes()).hexdigest():
            raise RuntimeError('Recovery workspace identity differs from the stored workflow')
        if state.get('model_settings', {'model': MODEL, 'effort': EFFORT}) != settings:
            raise RuntimeError('Recovery model or effort differs from the stored workflow')
        for name in {record['phase'] for record in state['turns']} & {'draft', 'plan'}:
            check_phase_artifact(workspace, name)
    else:
        state = {'workspace': str(workspace), 'task_sha256': hashlib.sha256(task_path.read_bytes()).hexdigest(),
                 'upstream_commit': UPSTREAM_COMMIT, 'profile': 'public-kda-manual-plan-codex-port',
                 'thread_id': None, 'attempts': 0, 'turns': [], 'decisions': {}, 'model_settings': settings}
    sessions = runtime / 'sessions'
    sessions.mkdir(mode=0o700, exist_ok=True)
    state['attempts'] += 1
    write_state(state_path, state)
    trace = runtime / f'attempt-{state["attempts"]:03d}'
    trace.mkdir(mode=0o700)
    argv = [sys.executable, '-B', str(Path(__file__).resolve()), '--workspace', str(workspace),
            '--runtime', str(runtime), '--auth-home', str(auth_home), '--app-server', '--parent-pid', str(os.getpid())]
    app = _AppServer(argv, workspace, trace)
    try:
        state['thread_id'] = open_thread(app, workspace, state['thread_id'], **settings)
        write_state(state_path, state)
        while True:
            phase = workflow_phase(state)
            outstanding = []
            if phase == 'implementation':
                if state['planning_sha256'] != planning_digests(workspace):
                    raise RuntimeError('Accepted KDA planning artifacts changed')
                results = trusted_results(workspace)
                outstanding = reconcile(state['decisions'], state['decisions'], results)
                publish_results(workspace, results, state['decisions'])
            record = run_turn(app, workspace, state['thread_id'], phase, phase_prompt(phase, task, outstanding),
                              **settings)
            check_phase_artifact(workspace, phase)
            if phase == 'plan':
                state['planning_sha256'] = planning_digests(workspace)
            if phase == 'implementation':
                if state['planning_sha256'] != planning_digests(workspace):
                    raise RuntimeError('Accepted KDA planning artifacts changed during implementation')
                results = trusted_results(workspace)
                recorded = decisions(workspace)
                missing = reconcile(recorded, state['decisions'], results)
                still_missing = set(outstanding).intersection(missing)
                if still_missing:
                    raise RuntimeError('KDA iteration did not resolve previously outstanding candidate decisions')
                record['decision_evaluation_ids'] = [ident for ident in recorded if ident not in state['decisions']]
                state['decisions'] = recorded
                publish_results(workspace, results, recorded)
            state['turns'].append(record)
            stop = implementation_stop(workspace, results) if phase == 'implementation' else None
            if stop:
                state['stop_reason'] = stop
            write_state(state_path, state)
            if stop:
                return
    finally:
        app.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', type=Path)
    parser.add_argument('--runtime', type=Path)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--auth-home', type=Path, default=AUTH_DEFAULT)
    parser.add_argument('--model')
    parser.add_argument('--effort')
    parser.add_argument('--preflight', action='store_true', help='Verify pinned prompt and skill layout without a model')
    parser.add_argument('--app-server', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--parent-pid', type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    explicit_model = args.model is not None or args.effort is not None
    if explicit_model and (ROOT != FYP_WSL_ROOT or not args.model or not args.effort or args.app_server):
        parser.error('Explicit model and effort belong to the FYP driver')
    if ROOT == FYP_WSL_ROOT and not args.app_server and not explicit_model:
        parser.error('The FYP driver requires the frozen model and effort')
    settings = {'model': args.model or MODEL, 'effort': args.effort or EFFORT}
    if args.preflight:
        load_prompt()
        skills_view()
        print(json.dumps({'status': 'static-pass', 'upstream_commit': UPSTREAM_COMMIT, **settings,
                          'phases': ['draft', 'plan', 'implementation'], 'model_requests': 0}))
        return 0
    if ROOT not in (WSL_ROOT, FYP_WSL_ROOT) or os.environ.get('WSL_DISTRO_NAME') != 'HISTORICAL_WSL':
        parser.error(f'The managed driver must run in HISTORICAL_WSL under {WSL_ROOT}')
    if args.workspace is None or args.runtime is None or not args.auth_home.is_absolute():
        parser.error('Expected --workspace, --runtime and an absolute --auth-home')
    workspace = args.workspace.resolve(strict=True)
    runtime = args.runtime.resolve()
    if workspace.parent != runtime.parent or workspace == runtime or not workspace.is_relative_to(ROOT / 'runs'):
        parser.error('Workspace and private runtime must be separate siblings inside a KDA run')
    if args.app_server:
        guard_parent(args.parent_pid)
        launch_app_server(workspace, runtime, args.auth_home)
        return 1

    def terminate(signum, _frame):
        # Unwind and close the app-server process group on an outer budget stop or a pause.
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, terminate)
    signal.signal(signal.SIGINT, terminate)
    run(workspace, runtime, args.resume, args.auth_home, **settings)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
