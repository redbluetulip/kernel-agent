"""Adapt the installed Legacy Workflow's task, execution and score boundaries."""
from __future__ import annotations

from contextlib import contextmanager
import os
from pathlib import Path
import shlex
import shutil
from unittest.mock import patch

from control import bundle, git, read, write


BASE = Path("/path/to/runtime")
ROOT = Path(__file__).resolve().parent
SCRATCH = '''"""Empty implementation starter for the public task."""\n\ndef run(**named_inputs):\n    raise NotImplementedError("Implement the public operator in kernel.py")\n'''
TOOL_HARNESS = '''"""Forward native test_kernel.py arguments to the frozen evaluation tool."""\nimport os\nimport sys\nos.execv("/atrex-tools/atrex-evaluate", ["atrex-evaluate", *sys.argv[1:]])\n'''
ROUTE = ("Use `atrex-evaluate` for correctness and timing of every listed workload with the frozen search seeds. "
         "It returns per-workload feedback and `performance_score`, the geometric mean of equally weighted shape speedups. "
         "Use `atrex-evaluate check --shape SHAPE_ID` for a quick correctness check and `atrex-evaluate profile "
         "--shape SHAPE_ID` for NCU. For a profile receipt, preserve its evidence in "
         "the native episode journal. Use these commands for all GPU execution. Keep the implementation in `kernel.py` "
         "with `run(**named_inputs)`. Write the GPU computation yourself in Triton or custom CUDA. The `reference.py` "
         "file contains the empty initialization stub. Read the public task in `TASK.md` and `task.json`. "
         "Keep candidates, plans, commits, checkpoints and handoffs in the standard Atrex locations.")


class NoQualifiedBaseline(RuntimeError):
    """V0 was evaluated but never passed the full qualification gate."""


def stage_runtime_policy(workspace):
    # Legacy installs these ignore rules at canonical setup and remounts plugin
    # resources in each episode. Commit the rules before taking the episode HEAD.
    rules = workspace / ".gitignore"
    if rules.is_symlink() or not rules.is_file() or "/.orchestrator_mode.json" not in rules.read_text(encoding="utf-8").splitlines():
        raise RuntimeError("Canonical runtime policy failed to install its Git ignore rules")
    git(workspace, "add", "-f", "--", ".gitignore")
    git(workspace, "rm", "-f", "--cached", "--ignore-unmatch", "--", ".orchestrator_mode.json")


def qualified_v0(workspace, measurements):
    head = git(workspace, "rev-parse", "HEAD").decode().strip()
    return measurements.latest(bundle(workspace, head))


def task_text(public, name, active_seconds):
    value = (public / name).read_text(encoding="utf-8")
    return value.replace("two effective hours", "six effective hours") if active_seconds == 21600 else value


def stage_problem(run, task, active_seconds=7200):
    folder = run / "problem" / task
    folder.mkdir(parents=True, exist_ok=True)
    public = ROOT / "tasks" / task
    sources = {"reference.py": SCRATCH, "test_kernel.py": TOOL_HARNESS,
               "metadata.json": task_text(public, "task.json", active_seconds)}
    for filename, value in sources.items():
        target = folder / filename
        if target.exists() and target.read_text(encoding="utf-8") != value:
            raise RuntimeError(f"Frozen native task file changed: {target}")
        target.write_text(value, encoding="utf-8")
    return folder


def launch_request(run, task, active_seconds=7200):
    from aka.contracts.workflow import CampaignRequest, CampaignRuntimeSettings, ProblemSource, WorkflowSettings
    from aka.contracts.workflow_launch import WorkflowLaunch

    base = run / "campaign"
    return WorkflowLaunch(CampaignRequest(
        ProblemSource(stage_problem(run, task, active_seconds), run / "problem-snapshot"),
        base / f"kernel_opt_{task}_common", f"{task}_common",
        WorkflowSettings(platform="RTX4060Laptop", arch="sm_89", framework="Triton", agent_cli="codex",
                         notes=task_text(ROOT / "tasks" / task, "TASK.md", active_seconds) + "\n\n" + ROUTE,
                         optimization_mode="leaderboard", framework_baseline="never", fast_episodes=0,
                         max_iters=2_147_483_647, target_util=0.0, token_budget=0, max_stall=0,
                         review_trace_mode="all"),
        CampaignRuntimeSettings(hardware="RTX4060Laptop")), base, "common")


def verification(measurements, request):
    from aka.contracts.evaluation import VerificationResult, VerificationRun

    files = bundle(request.workspace, request.candidate_commit or None)
    candidate = measurements.latest(files)
    if candidate is None:
        return VerificationResult("FAIL", None, None, None,
                                  error="Run a successful full-workload atrex-evaluate for this source before handoff")
    candidate_score = candidate.get("performance_score")
    candidate_latency = candidate.get("latency_us_geomean")
    accepted = bool(candidate.get("all_pass") and candidate_score
                    and candidate["active_seconds"] < measurements.clock.limit)
    incumbent = None
    if request.base_commit:
        incumbent = measurements.latest(bundle(request.workspace, request.base_commit))
        if incumbent is None:
            return VerificationResult("ERROR", candidate_latency, None, None, error="No qualified incumbent receipt")
    incumbent_score = incumbent.get("performance_score") if incumbent else None
    improvement = 100 * (candidate_score / incumbent_score - 1) if accepted and incumbent_score else None
    runs = [VerificationRun("candidate", 0, 0 if accepted else 1, candidate)]
    if incumbent:
        runs.insert(0, VerificationRun("incumbent", 0, 0, incumbent))
    return VerificationResult("PASS" if accepted else "FAIL", candidate_latency,
                              incumbent.get("latency_us_geomean") if incumbent else None, improvement, runs,
                              error="" if accepted else "Candidate needs a passing full-workload receipt within search budget",
                              artifact=str(measurements.root / candidate["evaluation_id"] / "receipt.json"),
                              candidate_performance_score=candidate_score, incumbent_performance_score=incumbent_score)


def run_native(run, task, measurements, process_runner, *, preflight=False, check_prepared=None):
    from aka.contracts.workflow_launch import encode_launch
    from aka.legacy.agent.selection import LegacyAgent
    from aka.legacy.compat.launch import PROFILES_DIR, run_workflow
    from aka.legacy.evaluation.local_results import _record_local_test_result
    from aka.legacy.execution.campaign_runtime import CampaignExecution
    from aka.legacy.workflow import campaign as campaign_module, episode, policy, services
    from aka.legacy.workflow.baseline import WorkflowBaseline
    from aka.legacy.workflow.startup import WorkflowStartup
    from aka.legacy.task.candidate_workspace.state import latest_version

    active_seconds = measurements.clock.limit if measurements.clock is not None else 7200
    launch = launch_request(run, task, active_seconds)
    workspace = launch.request.workspace
    public = ROOT / "tasks" / task
    owner = LegacyAgent.__init__
    native_setup = campaign_module.Campaign.setup_baseline
    native_render = campaign_module.render_prompt
    native_episode_render = episode._render
    native_policy = policy.optimization_mode_directive
    native_campaign = WorkflowStartup._run_campaign_with_lease
    native_prepare = campaign_module.Campaign.prepare

    def agent_init(self, **options):
        owner(self, **{**options, "process_runner": process_runner})

    def setup(self):
        self.workspace.mkdir(parents=True, exist_ok=True)
        for name in ("TASK.md", "task.json"):
            (self.workspace / name).write_text(task_text(public, name, active_seconds), encoding="utf-8")
        try:
            native_setup(self)
        except RuntimeError as error:
            if str(error).startswith("setup recovery left an incomplete baseline") and measurements.failed_v0_receipts():
                raise NoQualifiedBaseline("Native V0 exhausted its setup and recovery without full correctness") from error
            raise
        result = qualified_v0(self.workspace, measurements)
        if result is None and not list(measurements.receipts(eligible=True)):
            failed = measurements.failed_v0_receipts()
            retry_path = run / "v0-diagnostic-retry.json"
            if failed and not measurements.cancelled() and not retry_path.exists():
                latest = max(failed, key=lambda receipt: receipt["completed_at"])
                write(retry_path, {"trigger_evaluation_id": latest["evaluation_id"],
                                    "active_seconds": measurements.clock.state()["active_seconds"]})
                session = self._run_session(
                    self.workspace,
                    "Recover V0 from the existing implementation. Last full receipt "
                    f"{latest['evaluation_id']} passed {latest['correctness_passed']}/{latest['correctness_total']} workloads. "
                    "Use the saved tool feedback and quick checks to diagnose the failures. Submit a corrected "
                    "full-workload evaluation only within the remaining search budget. "
                    "Commit the exact passing implementation as V0 and finish setup. " + ROUTE,
                    timeout=self.setup_timeout, agent_cli=self.agent_cli, reasoning_effort="medium",
                    environment=self.agent_environment(), remote=True,
                )
                self._account(session, "V0 diagnostic retry")
                if session.exit_status != 0:
                    raise RuntimeError(f"V0 diagnostic session failed (exit={session.exit_status})")
                result = qualified_v0(self.workspace, measurements)
            if result is None and failed and not list(measurements.receipts(eligible=True)):
                raise NoQualifiedBaseline("V0 has no fully correct full-workload receipt")
        if result is None:
            raise RuntimeError("Native V0 has no verified full-workload receipt for the committed source")
        _record_local_test_result(self.workspace, "v0", result)
        stage_runtime_policy(self.workspace)
        git(self.workspace, "add", "memory/v0.json", "TASK.md", "task.json", "test_kernel.py")
        git(self.workspace, "commit", "--allow-empty", "-m", "Attach frozen V0 evaluator receipt and runtime policy")

    def prepare(self, **kwargs):
        if latest_version(self.workspace) >= 0:
            head = git(self.workspace, "rev-parse", "HEAD").decode().strip()
            if measurements.latest(bundle(self.workspace, head)) is None:
                raise RuntimeError("Resume requires a verified receipt for the current canonical source")
        return native_prepare(self, **kwargs)

    def render(template, **values):
        if template.name == "setup.md":
            # Only the problem/evaluation instructions are replaced. Native setup still owns V0 and its recovery.
            return ("# Atrex V0 setup\n\nCreate the first correct implementation from the empty starter. "
                    "Read TASK.md and task.json in the current workspace. " + ROUTE + "\n\n"
                    "Use the returned RESULT_JSON to write baseline_report.md and memory/v0.json using "
                    "the installed aka.legacy.workflow.memory_manager. Include all real shape latencies "
                    "and the actual performance_score. Stage kernel.py and the baseline files, then commit "
                    "with message `V0: baseline kernel`. Finish this setup session after committing V0.\n\n"
                    + values.get("HARDWARE", ""))
        return native_render(template, **values)

    def policy_text(mode, framework, *, source_checks_enabled=True):
        if mode == "leaderboard":
            return ROUTE + "\nExternal implementations, third-party operator calls and GPU work outside the tool are forbidden."
        return native_policy(mode, framework, source_checks_enabled=source_checks_enabled)

    def render_episode(template, values):
        return (native_episode_render(template, values)
                .replace("authoritative ABBA verification", "verification of frozen full-workload receipts")
                .replace("`python -m aka.legacy.execution.cli ... --`", "`atrex-evaluate` and its check/profile commands"))

    class FrozenExperiment:
        def run(self, request):
            return verification(measurements, request)

        def run_command(self, command):
            raise ValueError(f"Unregistered GPU execution operation: {command.operation}")

    @contextmanager
    def experiment(self, *, formal=False):
        yield FrozenExperiment()

    def provider_command(self, command):
        if len(command) < 2 or command[1] != "test_kernel.py":
            raise ValueError("Unregistered native evaluator command")
        return shlex.join(["atrex-evaluate", *command[2:]])

    def check_startup(self, request, problem):
        if not preflight:
            return native_campaign(self, request, problem)
        campaign = self._workflow._campaign(request, problem)
        content = campaign.problem_provider.content(problem, campaign.workspace)
        assert request.workspace == workspace and not problem.evaluation.runtime_root
        assert content.evaluation.harness.source.read_text(encoding="utf-8") == TOOL_HARNESS
        if check_prepared:
            campaign.prepare()
            check_prepared(campaign)
        write(run / "native-preflight.json", dict(task=task, campaign=type(campaign).__name__,
              workflow=type(self._workflow).__name__, startup=type(self).__name__,
              agent=type(campaign.agent).__name__, workspace=str(workspace),
              problem_snapshot=str(problem.snapshot_directory), needs_model=False, needs_gpu=False,
              simulated_v0=bool(check_prepared),
              source_sha256=__import__("hashlib").sha256(SCRATCH.encode()).hexdigest()))
        return 0

    # Existing workflow composition with the resource roots that contain external solutions removed.
    profile = read(PROFILES_DIR / "workflow.json")
    profile["resources"] = []
    profile_path = run / "workflow-profile.json"
    write(profile_path, profile)
    shutil.copytree(PROFILES_DIR / "compositions", run / "compositions", dirs_exist_ok=True)
    os.environ.update(ATREX_SANDBOX_URL="http://127.0.0.1:0", ATREX_ENVIRONMENT_RESTART_SUPERVISED="1",
                      ATREX_PLUGIN_PATHS="[]", ATREX_PLUGIN_DIR="")
    from contextlib import ExitStack

    replacements = (
        (LegacyAgent, "__init__", agent_init),
        (campaign_module.Campaign, "setup_baseline", setup),
        (campaign_module.Campaign, "prepare", prepare),
        (campaign_module.Campaign, "_mode_directive", lambda self: policy_text(self.optimization_mode, self.framework)),
        (campaign_module, "render_prompt", render),
        (episode, "_render", render_episode),
        (policy, "optimization_mode_directive", policy_text),
        (CampaignExecution, "directive", lambda self, **_: ROUTE),
        (WorkflowBaseline, "evaluator_directive", lambda self: ROUTE),
        (services.WorkflowServices, "experiment", experiment),
        (services.WorkflowServices, "sandbox_command", provider_command),
        (WorkflowStartup, "_run_campaign_with_lease", check_startup),
    )
    with ExitStack() as stack:
        for target, name, substitute in replacements:
            stack.enter_context(patch.object(target, name, substitute))
        return run_workflow(BASE / "atrex-kernel-agent", encode_launch(launch), profile=str(profile_path))
