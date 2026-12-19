"""Subprocess-isolated runner and tensor comparator for A/B equivalence checks."""

from __future__ import annotations

import dataclasses
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import torch

DEFAULT_ARCHIVE_ROOT = Path(
    "/run/media/ilya/HDD2TB/ilya/planck-archive/projects/mx-alleged-re1n"
)
CANDIDATE_ROOT = Path(__file__).resolve().parents[2]


@dataclasses.dataclass(frozen=True)
class ComponentDiff:
    name: str
    max_abs_diff: float
    mean_abs_diff: float
    exact_match: bool
    passed: bool
    detail: str = ""


def get_archive_root() -> Path:

    env_path = os.environ.get("MX_ALLEGED_ARCHIVE_ROOT")
    if env_path:
        return Path(env_path)

    return DEFAULT_ARCHIVE_ROOT


def run_probe_in_repo(
    repo_root: Path,
    probe_name: str,
    payload: dict[str, Any] | None = None,
    *,
    extra_env: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Execute a probe inside a fresh Python subprocess pinned to ``repo_root``."""

    probes_script = Path(__file__).resolve().with_name("probes.py")

    with tempfile.TemporaryDirectory(prefix=f"eq_{probe_name}_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        in_path = tmp_path / "input.json"
        out_path = tmp_path / "output.pt"
        in_path.write_text(json.dumps(payload or {}), encoding="utf-8")

        env = os.environ.copy()
        env["PYTHONPATH"] = str(repo_root)
        env["FLASH_ATTN_BACKEND"] = "naive"
        env["DISABLE_FP8"] = "1"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        env["TORCH_COMPILE_DISABLE"] = "1"
        if extra_env:
            env.update(extra_env)

        cmd = [
            sys.executable,
            str(probes_script),
            "--repo-root",
            str(repo_root),
            "--probe",
            probe_name,
            "--input",
            str(in_path),
            "--output",
            str(out_path),
        ]

        proc = subprocess.run(
            cmd,
            cwd=str(repo_root),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )

        if proc.returncode != 0:
            raise RuntimeError(
                f"Probe {probe_name!r} failed in {repo_root} (exit={proc.returncode}):\n"
                f"--- STDOUT ---\n{proc.stdout}\n"
                f"--- STDERR ---\n{proc.stderr}"
            )

        return torch.load(out_path, map_location="cpu", weights_only=False)


def run_ab_probe(
    probe_name: str,
    payload: dict[str, Any] | None = None,
    *,
    archive_root: Path | None = None,
    candidate_root: Path | None = None,
    extra_env: dict[str, str] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run the same probe in both the read-only archive and the candidate repo."""

    ref_root = archive_root or get_archive_root()
    cand_root = candidate_root or CANDIDATE_ROOT

    ref_out = run_probe_in_repo(ref_root, probe_name, payload, extra_env=extra_env)
    cand_out = run_probe_in_repo(cand_root, probe_name, payload, extra_env=extra_env)

    return ref_out, cand_out


def _compare_single(
    name: str,
    ref_val: Any,
    cand_val: Any,
    atol: float,
) -> ComponentDiff:

    if isinstance(ref_val, torch.Tensor) and isinstance(cand_val, torch.Tensor):
        if tuple(ref_val.shape) != tuple(cand_val.shape):
            return ComponentDiff(
                name=name,
                max_abs_diff=float("inf"),
                mean_abs_diff=float("inf"),
                exact_match=False,
                passed=False,
                detail=f"shape mismatch: {tuple(ref_val.shape)} vs {tuple(cand_val.shape)}",
            )

        if ref_val.dtype != cand_val.dtype:
            return ComponentDiff(
                name=name,
                max_abs_diff=float("inf"),
                mean_abs_diff=float("inf"),
                exact_match=False,
                passed=False,
                detail=f"dtype mismatch: {ref_val.dtype} vs {cand_val.dtype}",
            )

        exact = bool(torch.equal(ref_val, cand_val))
        if ref_val.numel() == 0:
            return ComponentDiff(name, 0.0, 0.0, exact, exact)

        if exact:
            max_diff = 0.0
            mean_diff = 0.0
        else:
            same_inf = torch.isinf(ref_val) & (ref_val == cand_val)
            diff = (ref_val.double() - cand_val.double()).abs()
            diff = torch.where(same_inf, torch.zeros_like(diff), diff)
            max_diff = float(diff.max().item())
            mean_diff = float(diff.mean().item())
        passed = exact if atol == 0.0 else max_diff <= atol
        return ComponentDiff(name, max_diff, mean_diff, exact, passed)

    if isinstance(ref_val, (int, float)) and isinstance(cand_val, (int, float)):
        diff_val = abs(float(ref_val) - float(cand_val))
        exact = ref_val == cand_val
        passed = exact if atol == 0.0 else diff_val <= atol
        return ComponentDiff(name, diff_val, diff_val, exact, passed)

    if isinstance(ref_val, dict) and isinstance(cand_val, dict):
        ref_keys = list(ref_val.keys())
        cand_keys = list(cand_val.keys())
        if set(ref_keys) != set(cand_keys):
            missing = sorted(set(ref_keys) - set(cand_keys))
            extra = sorted(set(cand_keys) - set(ref_keys))
            return ComponentDiff(
                name=name,
                max_abs_diff=float("inf"),
                mean_abs_diff=float("inf"),
                exact_match=False,
                passed=False,
                detail=f"key mismatch: missing={missing[:5]}, extra={extra[:5]}",
            )

        worst_max = 0.0
        mean_sum = 0.0
        exact_all = True
        first_fail = ""

        for key in ref_keys:
            sub = _compare_single(f"{name}.{key}", ref_val[key], cand_val[key], atol)
            worst_max = max(worst_max, sub.max_abs_diff)
            mean_sum += sub.mean_abs_diff
            exact_all = exact_all and sub.exact_match
            if not sub.passed and not first_fail:
                first_fail = f"{key} (max={sub.max_abs_diff:.3e} {sub.detail})".strip()

        avg_mean = mean_sum / max(1, len(ref_keys))
        return ComponentDiff(name, worst_max, avg_mean, exact_all, first_fail == "", first_fail)

    if isinstance(ref_val, (list, tuple)) and isinstance(cand_val, (list, tuple)):
        if type(ref_val) is not type(cand_val) or len(ref_val) != len(cand_val):
            return ComponentDiff(
                name=name,
                max_abs_diff=float("inf"),
                mean_abs_diff=float("inf"),
                exact_match=False,
                passed=False,
                detail=f"sequence mismatch: len {len(ref_val)} vs {len(cand_val)}",
            )

        worst_max = 0.0
        mean_sum = 0.0
        exact_all = True
        first_fail = ""

        for idx, (rv, cv) in enumerate(zip(ref_val, cand_val, strict=True)):
            sub = _compare_single(f"{name}[{idx}]", rv, cv, atol)
            worst_max = max(worst_max, sub.max_abs_diff)
            mean_sum += sub.mean_abs_diff
            exact_all = exact_all and sub.exact_match
            if not sub.passed and not first_fail:
                first_fail = f"[{idx}] (max={sub.max_abs_diff:.3e} {sub.detail})".strip()

        avg_mean = mean_sum / max(1, len(ref_val))
        return ComponentDiff(name, worst_max, avg_mean, exact_all, first_fail == "", first_fail)

    exact = ref_val == cand_val
    return ComponentDiff(
        name=name,
        max_abs_diff=0.0 if exact else float("inf"),
        mean_abs_diff=0.0 if exact else float("inf"),
        exact_match=exact,
        passed=exact,
        detail="" if exact else f"value mismatch: {ref_val!r} vs {cand_val!r}",
    )


def compare_snapshots(
    ref: dict[str, Any],
    cand: dict[str, Any],
    *,
    default_atol: float = 0.0,
    component_atols: dict[str, float] | None = None,
) -> list[ComponentDiff]:
    """Compare named components in order and report exact max/mean abs diff."""

    atols = component_atols or {}
    results: list[ComponentDiff] = []

    if set(ref.keys()) != set(cand.keys()):
        missing = sorted(set(ref.keys()) - set(cand.keys()))
        extra = sorted(set(cand.keys()) - set(ref.keys()))
        raise AssertionError(f"Snapshot key mismatch: missing={missing}, extra={extra}")

    for key, ref_val in ref.items():
        tol = atols.get(key, default_atol)
        results.append(_compare_single(key, ref_val, cand[key], tol))

    return results


def assert_snapshots_match(
    ref: dict[str, Any],
    cand: dict[str, Any],
    *,
    default_atol: float = 0.0,
    component_atols: dict[str, float] | None = None,
) -> list[ComponentDiff]:
    """Compare snapshots and fail fast with a readable table on first mismatch."""

    diffs = compare_snapshots(
        ref,
        cand,
        default_atol=default_atol,
        component_atols=component_atols,
    )

    failures = [d for d in diffs if not d.passed]
    if failures:
        table = format_diff_table(diffs)
        first = failures[0]
        raise AssertionError(
            f"Equivalence mismatch starting at {first.name!r} "
            f"(max_abs_diff={first.max_abs_diff:.3e}, detail={first.detail!r}):\n\n{table}"
        )

    return diffs


def format_diff_table(diffs: list[ComponentDiff]) -> str:

    lines = [
        "| Component | Max abs diff | Mean abs diff | Status | Detail |",
        "|---|---:|---:|:---:|---|",
    ]

    for d in diffs:
        status = "PASS" if d.passed else "FAIL"
        lines.append(
            f"| {d.name} | {d.max_abs_diff:.3e} | {d.mean_abs_diff:.3e} | {status} | {d.detail} |"
        )

    return "\n".join(lines)
