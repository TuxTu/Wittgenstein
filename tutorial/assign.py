#!/usr/bin/env python3
"""The tutorial's assignment tool (standard library only; any Python >= 3.8).

    python3 tutorial/assign.py list                      # the assignments, in order
    python3 tutorial/assign.py start A05                 # branch tutorial/a05, rebuild functions blanked
    python3 tutorial/assign.py start A05 --extend-only   # branch tutorial/a05-extend, nothing blanked
    python3 tutorial/assign.py check A05                 # the rebuild checks
    python3 tutorial/assign.py check A05 --extend        # the extension's acceptance checks
    python3 tutorial/assign.py check A05 --all           # both
    python3 tutorial/assign.py solution A05 [--apply]    # the reference extension (a patch)
    python3 tutorial/assign.py selftest [A05 ...]        # maintainers: every assignment still works

Checks run pytest on the CPU against a tiny checkpoint (``models/tiny/<family>``,
made by ``scripts/make_tiny.py``; ``--family`` picks one, default qwen3). The
Python that runs them is ``$WITT_TUTORIAL_PYTHON`` if set, else this
interpreter if it has torch, else the container's (``scripts/env.sh``).

How an assignment is defined (``ASSIGNMENTS`` below):

* ``rebuild``: functions ``start`` replaces with ``raise NotImplementedError``,
  keeping their signature and docstring; ``checks`` must pass once they are
  rebuilt. ``selftest`` blanks each one alone and requires the checks to fail,
  so every blanked function is covered by a check.
* ``extend``: acceptance checks of a feature the main line does not have;
  ``solution`` is its reference implementation (a patch, applied on top of the
  ``after`` assignments' solutions). ``selftest`` requires the checks to fail
  without it and pass with it, together with the rebuild checks.
* ``mutants`` (A09): the student writes ``student_test``; it must pass on the
  real code and fail on each planted bug (``tests/tutorial/mutants.py``).
"""
from __future__ import annotations

import argparse
import ast
import os
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
TUT = "tests/tutorial"


@dataclass
class Assignment:
    title: str
    doc: str
    hours: str
    rebuild: List[Tuple[str, str]] = field(default_factory=list)      # (file, qualified name)
    checks: List[str] = field(default_factory=list)                   # pytest node ids
    extend: List[str] = field(default_factory=list)                   # acceptance node ids
    solution: Optional[str] = None                                    # tutorial/solutions/...
    after: List[str] = field(default_factory=list)                    # solutions applied first
    gpu_extend: bool = False                                          # the extension needs a GPU
    gpu_checks: bool = False                                          # the checks need a GPU
    student_test: Optional[str] = None                                # A09: the file the student writes
    mutants: List[str] = field(default_factory=list)


F = "tests/test_frontend.py::"
C = "tests/test_compile.py::"
R = "tests/test_runtime_cpu.py::"
T = "tests/test_torch_backend.py::"

ASSIGNMENTS: Dict[str, Assignment] = {
    "A00": Assignment(
        "Setup and a tour of the layers", "tutorial/00-setup.md", "1-2",
        checks=[f"{TUT}/test_a00_tour.py", "tests/test_arch.py"]),
    "A01": Assignment(
        "Addresses: selectors, sites and the IR", "tutorial/01-addresses.md", "2-3",
        rebuild=[("witt/ir.py", "sel"), ("witt/ir.py", "resolve_layers"),
                 ("witt/core/sites.py", "canonical"), ("witt/core/sites.py", "check_site")],
        checks=[f"{TUT}/test_a01_addresses.py", f"{C}test_resid_pre_is_canonicalized",
                f"{C}test_bad_sites_fail_before_anything_runs",
                "tests/test_arch.py::test_missing_sites_are_rejected_before_anything_runs",
                f"{F}test_addressing_binds_token_layer_module_left_to_right",
                f"{F}test_empty_and_repeated_selections"],
        extend=[f"{TUT}/test_a01_masks.py"], solution="tutorial/solutions/a01-masks.patch"),
    "A02": Assignment(
        "The front end: activations as tensors, edits, versions", "tutorial/02-frontend.md", "3-4",
        rebuild=[("witt/frontend/address.py", "bind_next"), ("witt/frontend/address.py", "Location.narrow"),
                 ("witt/frontend/ref.py", "record"),
                 ("witt/frontend/roots.py", "Prompt._token_selector")],
        checks=[f"{TUT}/test_a02_frontend.py",
                f"{F}test_addressing_binds_token_layer_module_left_to_right",
                f"{F}test_shape_errors_surface_where_written", f"{F}test_a_held_reference_is_a_snapshot",
                f"{F}test_patch_ops_record_one_patch_each", f"{F}test_self_reference_reads_the_previous_version",
                f"{F}test_prompt_group_stacks_reads_and_broadcasts_writes",
                "tests/test_tensor.py::test_an_activation_is_used_as_a_tensor_with_its_shape_known",
                "tests/test_tensor.py::test_every_depth_of_the_hierarchy_is_an_activation_ref",
                "tests/test_tensor.py::test_an_address_has_no_value_until_its_module_is_bound",
                "tests/test_tensor.py::test_every_torch_operation_gives_what_it_gives_on_the_numbers",
                "tests/test_tensor.py::test_in_place_operations_are_edits"],
        extend=[f"{TUT}/test_a02_find.py"], solution="tutorial/solutions/a02-find.patch"),
    "A03": Assignment(
        "The compiler, part 1: plan()", "tutorial/03-plan.md", "3-4",
        rebuild=[("witt/compile.py", "_stages"), ("witt/compile.py", "_Coverage._positions"),
                 ("witt/compile.py", "_mark_differentiable"), ("witt/compile.py", "_ride_along")],
        checks=[f"{TUT}/test_a03_plan.py", "tests/test_compile.py",
                f"{F}test_one_compute_is_one_backend_call_and_reuses_captures",
                f"{F}test_values_of_forward_states_feed_differentiable_patches",
                f"{F}test_gradients_at_generated_positions_are_refused_clearly"],
        extend=[f"{TUT}/test_a03_dedup.py"], solution="tutorial/solutions/a03-dedup.patch"),
    "A04": Assignment(
        "The compiler, part 2: lower(), the wire format and the resolver", "tutorial/04-wire.md", "3-4",
        rebuild=[("witt/wire.py", "Positions.segments"), ("witt/wire.py", "ranges_index"),
                 ("witt/wire.py", "keep_latest"), ("witt/compile.py", "_split"),
                 ("witt/compile.py", "token_positions")],
        checks=[f"{TUT}/test_a04_wire.py", f"{R}test_segments_match_brute_force",
                f"{R}test_ranges_index_concatenates_ranges",
                f"{R}test_assemble_keeps_latest_capture_of_a_recomputed_position",
                f"{C}test_lower_splits_layers_and_broadcasts_tokens",
                f"{C}test_lower_per_token_and_per_layer_values", f"{C}test_lower_rejects_unbroadcastable_value",
                f"{C}test_window_range_and_list", f"{C}test_wire_round_trip_and_validation"],
        extend=[f"{TUT}/test_a04_same_value.py"], solution="tutorial/solutions/a04-same-value.patch"),
    "A05": Assignment(
        "Edits: one definition, every backend", "tutorial/05-edits.md", "3-4",
        rebuild=[("witt/edits.py", "apply"), ("witt/edits.py", "delta"),
                 ("witt/edits.py", "site_problem")],
        checks=[f"{TUT}/test_a05_edits.py", f"{R}test_plain_kernels_match_reference",
                f"{R}test_stream_kernels_edit_the_sum", f"{F}test_patched_values_match_the_wire_program",
                f"{F}test_patch_ops_record_one_patch_each"],
        extend=[f"{TUT}/test_a05_reflect.py"], solution="tutorial/solutions/a05-reflect.patch"),
    "A06": Assignment(
        "Read transforms: reduce where the activation is", "tutorial/06-transforms.md", "3",
        rebuild=[("witt/transforms.py", "apply"), ("witt/transforms.py", "Transform.width"),
                 ("witt/transforms.py", "Transform.check")],
        checks=[f"{TUT}/test_a06_transforms.py", f"{T}test_logits_site_and_transforms",
                f"{T}test_lens_runs_in_chunks_with_the_same_result",
                f"{F}test_lens_of_the_last_layer_is_the_logits",
                f"{F}test_topk_returns_the_largest_entries_and_their_indices",
                f"{F}test_feature_read_is_the_encoding_of_the_activation",
                f"{F}test_misplaced_readouts_fail_where_written"],
        extend=[f"{TUT}/test_a06_entropy.py"], solution="tutorial/solutions/a06-entropy.patch"),
    "A07": Assignment(
        "The executor and the store: stages, what is kept, materialize", "tutorial/07-executor.md", "3-4",
        rebuild=[("witt/store.py", "_select"), ("witt/store.py", "_lacks"),
                 ("witt/store.py", "Store.evict"), ("witt/execute.py", "evaluate_value")],
        checks=[f"{TUT}/test_a07_executor.py", f"{C}test_materialize_shapes_follow_the_frontend_contract",
                "tests/test_store.py::test_which_positions_a_capture_lacks",
                "tests/test_store.py::test_blank_fill_and_read_across_edits",
                "tests/test_store.py::test_the_limit_drops_the_least_recently_used_entries",
                f"{F}test_one_compute_is_one_backend_call_and_reuses_captures",
                f"{F}test_a_small_cache_never_drops_what_a_running_compute_reads",
                f"{F}test_patch_from_another_prompt"],
        extend=[f"{TUT}/test_a07_dry_run.py"], solution="tutorial/solutions/a07-dry-run.patch"),
    "A08": Assignment(
        "The torch backend: hooks, padding, sampling", "tutorial/08-torch-backend.md", "4",
        rebuild=[("witt/backends/torch/forward.py", "plan"), ("witt/backends/torch/__init__.py", "sample"),
                 ("witt/backends/torch/__init__.py", "TorchBackend._component")],
        checks=[f"{TUT}/test_a08_torch.py", f"{T}test_matches_oracle_at_every_site",
                f"{T}test_padded_batch_equals_single_requests", f"{T}test_generation_matches_oracle",
                f"{T}test_top_k_and_top_p_restrict_sampling", f"{F}test_top_k_one_samples_greedily",
                f"{T}test_knockout_and_patterns_in_a_padded_batch_match_them_alone"],
        extend=[f"{TUT}/test_a08_min_p.py"], solution="tutorial/solutions/a08-min-p.patch"),
    "A09": Assignment(
        "Testing against an oracle", "tutorial/09-oracle.md", "3-4",
        rebuild=[("witt/backends/reference.py", "_Request.visit"),
                 ("witt/backends/reference.py", "_Request.result")],
        checks=["tests/test_reference.py"],
        student_test="tests/test_student_oracle.py",
        solution="tutorial/solutions/a09_test_student_oracle.py",
        mutants=["padding", "resid_mid", "read_before_edit"]),
    "A10": Assignment(
        "The serving runtime, on the CPU", "tutorial/10-serving-runtime.md", "4",
        rebuild=[("witt/backends/serving/forward.py", "apply_stream"),
                 ("witt/backends/serving/forward.py", "plan_request"),
                 ("witt/backends/serving/runtime.py", "_assemble")],
        checks=["tests/test_runtime_cpu.py", "tests/test_serving_hooks.py"],
        extend=[f"{TUT}/test_a10_bench.py"], solution="tutorial/solutions/a10-bench.patch"),
    "A11": Assignment(
        "Serving engines on the GPU: SGLang and vLLM", "tutorial/11-engines.md", "4-6",
        checks=["tests/test_serving.py::test_plugin_is_active",
                "tests/test_serving.py::test_clean_captures_match_oracle",
                "tests/test_serving.py::test_edits_match_oracle",
                "tests/test_serving.py::test_decode_steering_matches_oracle",
                "tests/test_serving.py::test_clean_neighbor_is_bitwise_unaffected",
                "tests/test_graph_resident.py"],
        extend=[f"{TUT}/test_a11_min_p_engines.py"], solution="tutorial/solutions/a11-min-p-engines.patch",
        after=["A08"], gpu_checks=True, gpu_extend=True),
    "A12": Assignment(
        "Live monitoring", "tutorial/12-monitor.md", "3",
        rebuild=[("witt/frontend/monitor.py", "_trigger"), ("witt/frontend/monitor.py", "Monitor._deliver")],
        checks=[f"{TUT}/test_a12_monitor.py",
                f"{F}test_monitor_reports_every_position_as_it_is_computed",
                f"{F}test_monitor_triggers_on_tokens_text_and_values",
                f"{F}test_monitor_of_a_group_reports_each_member",
                f"{R}test_live_rows_leave_after_each_forward_with_their_tokens"],
        extend=[f"{TUT}/test_a12_regex.py"], solution="tutorial/solutions/a12-regex.patch"),
    "A13": Assignment(
        "Capstone: a research method on the public API", "tutorial/13-capstone.md", "4-6",
        rebuild=[("witt/methods/patching.py", "activation_patching")],
        checks=["tests/test_methods.py::test_activation_patching_is_one_site_at_a_time",
                f"{TUT}/test_a13_methods.py"],
        extend=[f"{TUT}/test_a13_sweep.py"], solution="tutorial/solutions/a13-sweep.patch"),
}


# ---------------------------------------------------------------------------
# Blanking
# ---------------------------------------------------------------------------

def _find(tree: ast.AST, qualname: str):
    node, parts = tree, qualname.split(".")
    for part in parts:
        node = next((n for n in getattr(node, "body", [])
                     if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                     and n.name == part), None)
        if node is None:
            raise SystemExit(f"assign.py: {qualname} not found (the code moved: update ASSIGNMENTS)")
    if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        raise SystemExit(f"assign.py: {qualname} is not a function")
    return node


def blank(root: Path, path: str, qualname: str, tag: str) -> None:
    """Replace a function's body by a NotImplementedError, keeping its
    signature, decorators and docstring."""
    file = root / path
    src = file.read_text()
    node = _find(ast.parse(src), qualname)
    body = node.body
    has_doc = (isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant)
               and isinstance(body[0].value.value, str))
    lines = src.splitlines(keepends=True)
    first = body[0].end_lineno if has_doc else body[0].lineno - 1      # 0-based start of the cut
    indent = " " * body[0].col_offset
    stub = (f'{indent}raise NotImplementedError("{tag}: rebuild {qualname} '
            f'(see {ASSIGNMENTS[tag].doc})")\n')
    file.write_text("".join(lines[:first]) + stub + "".join(lines[node.end_lineno:]))


# ---------------------------------------------------------------------------
# Running checks
# ---------------------------------------------------------------------------

def python_cmd() -> List[str]:
    """The interpreter checks run with: the course's container (the versions
    the checks were written against), or $WITT_TUTORIAL_PYTHON; this one when
    assign.py already runs inside the container."""
    if os.environ.get("WITT_TUTORIAL_PYTHON"):
        return os.environ["WITT_TUTORIAL_PYTHON"].split()
    if os.environ.get("APPTAINER_CONTAINER") or os.environ.get("SINGULARITY_CONTAINER"):
        return [sys.executable]
    env = ROOT / "scripts" / "env.sh"
    return ["bash", "-c", f'source "{env}" && witt_python "$@"', "witt_python"]


def _describe_run() -> str:
    """What a check is about to test: the commit, uncommitted work, the interpreter."""
    head = _git("rev-parse", "--short", "HEAD", check=False).strip() or "?"
    branch = _git("branch", "--show-current", check=False).strip() or "detached"
    dirty = " + uncommitted changes" if _git("status", "--porcelain", "-uno", check=False).strip() else ""
    py = os.environ.get("WITT_TUTORIAL_PYTHON") or (
        sys.executable if os.environ.get("APPTAINER_CONTAINER") else "the container (scripts/env.sh)")
    return f"checking {branch} at {head}{dirty}, with {py}"


def run_pytest(root: Path, nodeids: Sequence[str], family: str, *, gpu: bool = False,
               fail_fast: bool = False, quiet: bool = False, extra_env: Optional[Dict[str, str]] = None,
               extra_args: Sequence[str] = ()) -> Tuple[bool, str]:
    model = ROOT / "models" / "tiny" / family
    if not model.exists():
        raise SystemExit(f"assign.py: no checkpoint at {model}: run `witt_python scripts/make_tiny.py {family}`")
    env = dict(os.environ, WITT_TUTORIAL="1", WITT_TEST_MODEL=str(model),
               PYTHONPATH=str(root) + os.pathsep + os.environ.get("PYTHONPATH", ""),
               **(extra_env or {}))
    if not gpu:
        env["CUDA_VISIBLE_DEVICES"] = ""
        # torch's default, a thread per core, makes a tiny model crawl on a
        # shared login node: every small op waits for its slowest thread
        env.setdefault("OMP_NUM_THREADS", "8")
    cmd = [*python_cmd(), "-m", "pytest", "-q", "-p", "no:cacheprovider", "-W", "ignore::DeprecationWarning",
           *(["-x"] if fail_fast else []), *extra_args, *nodeids]
    if quiet:
        p = subprocess.run(cmd, cwd=root, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        out = p.stdout
    else:
        p = subprocess.run(cmd, cwd=root, env=env)
        out = ""
    return p.returncode == 0, out


def _tail(out: str) -> str:
    lines = [l for l in out.splitlines() if l.strip()]
    keep = [l for l in lines if l.startswith(("FAILED", "ERROR")) or " passed" in l or " failed" in l
            or " error" in l]
    return " | ".join((keep or lines)[-4:])


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

def _get(aid: str) -> Assignment:
    aid = aid.upper()
    if aid not in ASSIGNMENTS:
        raise SystemExit(f"assign.py: unknown assignment {aid}; see `assign.py list`")
    return ASSIGNMENTS[aid]


def _git(*args: str, check: bool = True) -> str:
    p = subprocess.run(["git", *args], cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if check and p.returncode:
        raise SystemExit(f"git {' '.join(args)}: {p.stderr.strip()}")
    return p.stdout


def cmd_list(_) -> None:
    for aid, a in ASSIGNMENTS.items():
        parts = [p for p, has in (("GPU lab", a.gpu_checks), ("rebuild", a.rebuild),
                                  ("test-writing" if a.student_test else "extend", a.extend or a.student_test))
                 if has]
        gpu = " (GPU)" if a.gpu_extend else ""
        print(f"{aid}  {a.title:52s} {a.hours:>4s} h  {' + '.join(parts) or 'tour'}{gpu}")
        print(f"     {a.doc}")


def cmd_targets(args) -> None:
    """Which functions each assignment asks you to rebuild: what the code you read
    early contains before you get there (read their docstrings, not their bodies)."""
    aids = [a.upper() for a in args.aids] or list(ASSIGNMENTS)
    for aid in aids:
        a = _get(aid)
        if a.rebuild:
            print(f"{aid}  " + ", ".join(f"{f}:{q}" for f, q in a.rebuild))


def cmd_start(args) -> None:
    aid, a = args.aid.upper(), _get(args.aid)
    targets = [] if args.extend_only else a.rebuild
    if not args.no_branch:
        if _git("status", "--porcelain", "--untracked-files=no").strip():
            raise SystemExit("assign.py: commit or stash your changes first (start makes a branch)")
        branch = f"tutorial/{aid.lower()}" + ("-extend" if args.extend_only else "")
        _git("switch", "-c", branch, *([args.base] if args.base else []))
        print(f"on a new branch, {branch}")
    for path, name in targets:
        blank(ROOT, path, name, aid)
        print(f"blanked {path}: {name}")
    if not args.no_branch and targets:
        msg = f"Tutorial {aid}: start ({len(targets)} functions to rebuild)"
        _git("commit", "-q", "-am", msg)
        print(f'committed "{msg}" (git diff HEAD shows your work)')
    check = f"python3 tutorial/assign.py check {aid}" + (" --extend" if args.extend_only else "")
    print(f"\n{aid}: {a.title}\nRead {a.doc}, then: {check}")


def cmd_check(args) -> None:
    aid, a = args.aid.upper(), _get(args.aid)
    want_rebuild = not args.extend or args.all
    want_extend = args.extend or args.all
    if args.extend and not args.all and not (a.extend or a.student_test):
        raise SystemExit(f"assign.py: {aid} has no extension; `check {aid}` runs its checks")
    print(_describe_run(), flush=True)
    ok, run = True, []                            # one pytest process for everything that runs here
    if want_rebuild and a.checks:
        if a.gpu_checks and not args.gpu:
            ok = _needs_gpu(aid, "")
        else:
            print(f"== {aid} {'rebuild checks' if a.rebuild else 'checks'}: {len(a.checks)} items", flush=True)
            run += a.checks
    if want_extend and a.extend:
        if a.gpu_extend and not args.gpu:
            ok = _needs_gpu(aid, " --extend")
        else:
            print(f"== {aid} extension checks: {len(a.extend)} items", flush=True)
            run += a.extend
    if run:
        ok &= run_pytest(ROOT, run, args.family, gpu=args.gpu, extra_args=args.pytest)[0]
    if want_extend and a.student_test:
        ok &= check_mutants(ROOT, a, args.family)
    print(f"\n{aid}: {'PASSED' if ok else 'NOT YET'}")
    sys.exit(0 if ok else 1)


def _needs_gpu(aid: str, flag: str) -> bool:
    print(f"== {aid}{flag}: needs a GPU. Inside an allocation (source scripts/env.sh first):\n"
          f"     python3 tutorial/assign.py check {aid}{flag} --gpu\n"
          f"   or as a job:\n"
          f"     sbatch -q devel --gpus=1 -t 30 -o logs/{aid.lower()}-%j.out --wrap "
          f"\"python3 tutorial/assign.py check {aid}{flag} --gpu\"\n"
          f"   WITT_SERVING=sglang|vllm picks the engine (export it before sbatch).")
    return False


def check_mutants(root: Path, a: Assignment, family: str, quiet: bool = False) -> bool:
    test = root / a.student_test
    if not test.exists():
        print(f"== write {a.student_test} first (tutorial/09-oracle.md, part 2)")
        return False
    from concurrent.futures import ThreadPoolExecutor

    def against(mutant: Optional[str]):            # the real code, or one planted bug
        extra = {} if mutant is None else dict(extra_env={"WITT_MUTANT": mutant},
                                               extra_args=["-p", "tests.tutorial.mutants"])
        return run_pytest(root, [a.student_test], family, quiet=True, fail_fast=mutant is not None, **extra)

    with ThreadPoolExecutor(len(a.mutants) + 1) as pool:   # each run is its own process
        results = list(pool.map(against, [None, *a.mutants]))
    ok, out = results[0]
    print(f"== your test on the real code: {'passes' if ok else 'FAILS'}   {_tail(out)}")
    caught = ok
    for name, (survived, _) in zip(a.mutants, results[1:]):
        print(f"== mutant {name:18s} {'SURVIVED (your test missed it)' if survived else 'caught'}")
        caught &= not survived
    return caught


def cmd_solution(args) -> None:
    a = _get(args.aid)
    if a.solution is None:
        raise SystemExit("assign.py: this assignment has no extension")
    path = ROOT / a.solution
    if not args.apply:
        print(path.read_text())
        return
    for dep in a.after:
        _apply(ROOT, ASSIGNMENTS[dep])
    _apply(ROOT, a)
    print(f"applied {a.solution}")


def _apply(root: Path, a: Assignment, source: Path = ROOT) -> None:
    src = source / a.solution
    if a.student_test:
        shutil.copy(src, root / a.student_test)
        return
    p = subprocess.run(["git", "apply", "--whitespace=nowarn", str(src)], cwd=root,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if p.returncode:
        raise RuntimeError(f"{a.solution} does not apply: {p.stdout.strip()}")


# ---------------------------------------------------------------------------
# Self-test (maintainers)
# ---------------------------------------------------------------------------

COPY = ("witt", "tests", "tutorial", "scripts", "examples", "docs", "README.md", "pyproject.toml")


def _copy(source: Path = ROOT) -> Path:
    tmp = Path(tempfile.mkdtemp(prefix="witt-tutorial-", dir=os.environ.get("TMPDIR")))
    for name in COPY:
        src = source / name
        if src.is_dir():
            shutil.copytree(src, tmp / name, ignore=shutil.ignore_patterns("__pycache__"))
        elif src.exists():
            shutil.copy(src, tmp / name)
    return tmp


def selftest_one(aid: str, family: str, gpu: bool, source: Path = ROOT) -> List[Tuple[str, bool, str]]:
    """``source``: the tree every copy is made from (cmd_selftest's snapshot)."""
    a = ASSIGNMENTS[aid]
    rows: List[Tuple[str, bool, str]] = []

    def record(what: str, ok: bool, out: str = "") -> None:
        rows.append((what, ok, _tail(out) if out else ""))
        print(f"  {'ok  ' if ok else 'FAIL'} {what}  {_tail(out) if out and not ok else ''}", flush=True)

    root = _copy(source)
    try:
        if a.checks and a.gpu_checks and not gpu:
            record("GPU checks skipped (--gpu runs them)", True)
        elif a.checks:
            ok, out = run_pytest(root, a.checks, family, quiet=True, gpu=gpu)
            record("checks pass on the reference code", ok, out)
        for path, name in a.rebuild:
            work = _copy(source)
            try:
                blank(work, path, name, aid)
                passed, out = run_pytest(work, a.checks, family, quiet=True, fail_fast=True)
                record(f"blanking {name} fails the checks", not passed, out if passed else "")
            finally:
                shutil.rmtree(work, ignore_errors=True)
        if a.extend and (gpu or not a.gpu_extend):
            base = root
            for dep in a.after:
                _apply(base, ASSIGNMENTS[dep], source)
            passed, out = run_pytest(base, a.extend, family, quiet=True, fail_fast=True, gpu=gpu)
            record("extension checks fail without the extension", not passed, out if passed else "")
            _apply(base, a, source)
            ok, out = run_pytest(base, [*a.extend, *([] if a.gpu_checks and not gpu else a.checks)],
                                 family, quiet=True, gpu=gpu)
            record("the reference extension passes, with the rebuild checks", ok, out)
        elif a.extend:
            record("GPU extension skipped (--gpu runs it)", True)
        if a.student_test:
            record("the checks reject a missing student test", not (root / a.student_test).exists())
            _apply(root, a, source)
            ok = check_mutants(root, a, family)
            record("the reference test passes and catches every mutant", ok)
    finally:
        shutil.rmtree(root, ignore_errors=True)
    return rows


def cmd_selftest(args) -> None:
    aids = [x.upper() for x in args.aids] or list(ASSIGNMENTS)
    for aid in aids:
        _get(aid)
    t0, failed = time.time(), []
    source = _copy()                 # the tree as it is now: edits made while this runs stay out
    try:
        for aid in aids:
            print(f"== {aid} {ASSIGNMENTS[aid].title}", flush=True)
            failed += [f"{aid}: {what}" for what, ok, _ in selftest_one(aid, args.family, args.gpu, source)
                       if not ok]
    finally:
        shutil.rmtree(source, ignore_errors=True)
    print(f"\nselftest: {len(aids)} assignments in {time.time() - t0:.0f} s, "
          f"{'all good' if not failed else str(len(failed)) + ' problems'}")
    for f in failed:
        print("  " + f)
    sys.exit(1 if failed else 0)


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list").set_defaults(fn=cmd_list)
    g = sub.add_parser("targets", help="the functions each assignment blanks")
    g.add_argument("aids", nargs="*")
    g.set_defaults(fn=cmd_targets)
    s = sub.add_parser("start")
    s.add_argument("aid")
    s.add_argument("--base", help="start the branch here (default: the current commit)")
    s.add_argument("--no-branch", action="store_true", help="blank in place; no branch, no commit")
    s.add_argument("--extend-only", action="store_true", help="a branch for Part 2 alone: nothing blanked")
    s.set_defaults(fn=cmd_start)
    c = sub.add_parser("check")
    c.add_argument("aid")
    c.add_argument("--extend", action="store_true", help="the extension's acceptance checks")
    c.add_argument("--all", action="store_true", help="rebuild and extension checks")
    c.add_argument("--family", default="qwen3")
    c.add_argument("--gpu", action="store_true", help="leave the GPU visible (GPU checks)")
    c.add_argument("--pytest", nargs=argparse.REMAINDER, default=[],
                   help="further pytest arguments, e.g. --pytest -k segments -x")
    c.set_defaults(fn=cmd_check)
    o = sub.add_parser("solution")
    o.add_argument("aid")
    o.add_argument("--apply", action="store_true")
    o.set_defaults(fn=cmd_solution)
    t = sub.add_parser("selftest")
    t.add_argument("aids", nargs="*")
    t.add_argument("--family", default="qwen3")
    t.add_argument("--gpu", action="store_true")
    t.set_defaults(fn=cmd_selftest)
    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
