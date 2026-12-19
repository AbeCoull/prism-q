#!/usr/bin/env python3
"""Audit git worktrees, merged PRs, and optional local board drift.

Reports worktree merge status and disk usage under target/worktrees/ by querying
`git log origin/main` and `gh pr list`. Optionally checks a markdown status board
for drifted PR entries when `--board` (or `PRISM_BOARD_FILE`) is supplied.

Pruning (`--prune`) defaults to dry-run mode and requires `--apply` to remove
worktrees. It refuses to remove any worktree with uncommitted changes, untracked
files, or unpushed local commits.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


PR_SUBJECT_RE = re.compile(r"\(#(\d+)\)\s*$")
PR_REF_RE = re.compile(r"(?<![A-Za-z0-9/])#(\d+)\b")


@dataclass
class PrRecord:
    number: int
    state: str
    head_ref: str
    head_oid: str
    title: str
    merged_at: str | None = None


@dataclass
class WorktreeInfo:
    path: str
    head: str
    branch: str | None
    detached: bool = False
    bare: bool = False
    prunable: bool = False


@dataclass
class WorktreeAudit:
    path: str
    name: str
    branch: str | None
    head: str
    size_bytes: int
    status: str
    pr_number: int | None
    dirty_files: int
    untracked_files: int
    unpushed_commits: int
    prunable: bool
    eligible_for_prune: bool
    refusal_reasons: list[str] = field(default_factory=list)


@dataclass
class BoardDrift:
    board_path: str
    stale_open_prs: list[dict[str, Any]] = field(default_factory=list)
    missing_open_prs: list[dict[str, Any]] = field(default_factory=list)
    stale_active_refs: list[dict[str, Any]] = field(default_factory=list)


def run_cmd(cmd: list[str], cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )


def format_bytes(num_bytes: int) -> str:
    value = float(num_bytes)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if value < 1024.0 or unit == "TiB":
            return f"{value:.1f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024.0
    return f"{num_bytes} B"


def directory_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    total = 0
    stack = [path]
    while stack:
        current = stack.pop()
        try:
            with os.scandir(current) as entries:
                for entry in entries:
                    try:
                        if entry.is_symlink():
                            continue
                        if entry.is_dir(follow_symlinks=False):
                            stack.append(Path(entry.path))
                        else:
                            total += entry.stat(follow_symlinks=False).st_size
                    except OSError:
                        continue
        except OSError:
            continue
    return total


def resolve_main_repo(repo_arg: str | None) -> Path:
    start = Path(repo_arg).resolve() if repo_arg else Path.cwd().resolve()
    res = run_cmd(["git", "rev-parse", "--path-format=absolute", "--git-common-dir"], cwd=start)
    if res.returncode != 0:
        raise RuntimeError(f"not a git repository: {start} ({res.stderr.strip()})")
    common_dir = Path(res.stdout.strip())
    if common_dir.name == ".git":
        return common_dir.parent
    return start


def parse_worktree_porcelain(output: str) -> list[WorktreeInfo]:
    worktrees: list[WorktreeInfo] = []
    current: dict[str, Any] = {}

    def flush() -> None:
        if not current:
            return
        worktrees.append(
            WorktreeInfo(
                path=current.get("worktree", ""),
                head=current.get("HEAD", ""),
                branch=current.get("branch"),
                detached=bool(current.get("detached", False)),
                bare=bool(current.get("bare", False)),
                prunable=bool(current.get("prunable", False)),
            )
        )
        current.clear()

    for raw_line in output.splitlines():
        line = raw_line.strip()
        if not line:
            flush()
            continue
        if line.startswith("worktree "):
            flush()
            current["worktree"] = line[len("worktree ") :].strip()
        elif line.startswith("HEAD "):
            current["HEAD"] = line[len("HEAD ") :].strip()
        elif line.startswith("branch "):
            ref = line[len("branch ") :].strip()
            if ref.startswith("refs/heads/"):
                ref = ref[len("refs/heads/") :]
            current["branch"] = ref
        elif line == "detached":
            current["detached"] = True
        elif line == "bare":
            current["bare"] = True
        elif line.startswith("prunable"):
            current["prunable"] = True
    flush()
    return worktrees


def load_git_merged_prs(repo: Path, base_ref: str, limit: int = 400) -> dict[int, str]:
    res = run_cmd(["git", "log", base_ref, f"-n{limit}", "--format=%H\t%s"], cwd=repo)
    if res.returncode != 0:
        return {}
    merged: dict[int, str] = {}
    for line in res.stdout.splitlines():
        parts = line.split("\t", 1)
        if len(parts) != 2:
            continue
        sha, subject = parts
        match = PR_SUBJECT_RE.search(subject)
        if match:
            merged[int(match.group(1))] = sha
    return merged


def load_gh_prs(repo: Path, limit: int = 200) -> tuple[list[PrRecord], str | None]:
    res = run_cmd(
        [
            "gh",
            "pr",
            "list",
            "--state",
            "all",
            "--limit",
            str(limit),
            "--json",
            "number,state,headRefName,headRefOid,title,mergedAt",
        ],
        cwd=repo,
    )
    if res.returncode != 0:
        msg = res.stderr.strip() or f"gh exited with {res.returncode}"
        return [], msg
    try:
        raw = json.loads(res.stdout)
    except json.JSONDecodeError as exc:
        return [], f"invalid gh JSON output: {exc}"
    records: list[PrRecord] = []
    for item in raw:
        records.append(
            PrRecord(
                number=int(item["number"]),
                state=str(item.get("state", "")).upper(),
                head_ref=str(item.get("headRefName", "")),
                head_oid=str(item.get("headRefOid", "")),
                title=str(item.get("title", "")),
                merged_at=item.get("mergedAt"),
            )
        )
    return records, None


def count_porcelain_status(wt_path: Path) -> tuple[int, int]:
    res = run_cmd(["git", "status", "--porcelain", "--untracked-files=all"], cwd=wt_path)
    if res.returncode != 0:
        return 1, 0
    dirty = 0
    untracked = 0
    for line in res.stdout.splitlines():
        if not line:
            continue
        if line.startswith("??"):
            untracked += 1
        else:
            dirty += 1
    return dirty, untracked


def is_ancestor(repo: Path, commit: str, base_ref: str) -> bool:
    if not commit:
        return False
    res = run_cmd(["git", "merge-base", "--is-ancestor", commit, base_ref], cwd=repo)
    return res.returncode == 0


def count_unpushed_commits(repo: Path, wt: WorktreeInfo, base_ref: str) -> int:
    if not wt.head:
        return 0
    if wt.branch:
        remote_ref = f"refs/remotes/origin/{wt.branch}"
        chk = run_cmd(["git", "rev-parse", "--verify", "--quiet", remote_ref], cwd=repo)
        if chk.returncode == 0:
            cnt = run_cmd(["git", "rev-list", "--count", f"{remote_ref}..{wt.head}"], cwd=repo)
            if cnt.returncode == 0:
                return int(cnt.stdout.strip() or "0")
    cnt = run_cmd(["git", "rev-list", "--count", f"{base_ref}..{wt.head}"], cwd=repo)
    if cnt.returncode == 0:
        return int(cnt.stdout.strip() or "0")
    return 1


def is_within(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def evaluate_worktree(
    repo: Path,
    wt: WorktreeInfo,
    worktree_root: Path,
    base_ref: str,
    prs_by_branch: dict[str, list[PrRecord]],
    measure_disk: bool = True,
) -> WorktreeAudit:
    wt_path = Path(wt.path)
    exists = wt_path.exists()
    size_bytes = directory_size_bytes(wt_path) if (measure_disk and exists) else 0
    in_root = is_within(wt_path, worktree_root)

    if wt.prunable or not exists:
        return WorktreeAudit(
            path=wt.path,
            name=wt_path.name,
            branch=wt.branch,
            head=wt.head[:8],
            size_bytes=size_bytes,
            status="prunable-missing",
            pr_number=None,
            dirty_files=0,
            untracked_files=0,
            unpushed_commits=0,
            prunable=True,
            eligible_for_prune=False,
            refusal_reasons=["metadata only (run `git worktree prune`)"],
        )

    dirty, untracked = count_porcelain_status(wt_path)
    unpushed = count_unpushed_commits(repo, wt, base_ref)
    ancestor = is_ancestor(repo, wt.head, base_ref)

    status = "unmerged"
    pr_number: int | None = None
    merged_exact = False

    if ancestor:
        status = "merged-ancestor"
        merged_exact = True

    if wt.branch and wt.branch in prs_by_branch:
        candidates = prs_by_branch[wt.branch]
        open_prs = [p for p in candidates if p.state == "OPEN"]
        merged_prs = [p for p in candidates if p.state == "MERGED"]
        if open_prs:
            status = "open-pr"
            pr_number = open_prs[0].number
            merged_exact = False
        elif merged_prs:
            pr = merged_prs[0]
            pr_number = pr.number
            if pr.head_oid and wt.head and (
                wt.head.startswith(pr.head_oid) or pr.head_oid.startswith(wt.head)
            ):
                status = "merged-pr"
                merged_exact = True
                unpushed = 0
            elif ancestor:
                status = "merged-ancestor"
                merged_exact = True
            else:
                status = "diverged-after-merge"
                merged_exact = False

    refusal_reasons: list[str] = []
    if not in_root:
        refusal_reasons.append(f"outside worktree root ({worktree_root})")
    if wt.detached:
        refusal_reasons.append("detached HEAD")
    if dirty > 0:
        refusal_reasons.append(f"{dirty} uncommitted change(s)")
    if untracked > 0:
        refusal_reasons.append(f"{untracked} untracked file(s)")
    if not merged_exact:
        refusal_reasons.append(f"not merged into {base_ref} ({status})")
    if unpushed > 0:
        refusal_reasons.append(f"{unpushed} unpushed commit(s)")

    eligible = len(refusal_reasons) == 0
    return WorktreeAudit(
        path=wt.path,
        name=wt_path.name,
        branch=wt.branch,
        head=wt.head[:8],
        size_bytes=size_bytes,
        status=status,
        pr_number=pr_number,
        dirty_files=dirty,
        untracked_files=untracked,
        unpushed_commits=unpushed,
        prunable=wt.prunable,
        eligible_for_prune=eligible,
        refusal_reasons=refusal_reasons,
    )


def parse_board_sections(text: str) -> dict[str, list[tuple[int, str]]]:
    sections: dict[str, list[tuple[int, str]]] = {}
    current = "_header"
    sections[current] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        if line.startswith("## "):
            current = line[3:].strip()
            sections.setdefault(current, [])
            continue
        sections.setdefault(current, []).append((lineno, line))
    return sections


def audit_board(
    board_path: Path,
    git_merged_prs: dict[int, str],
    gh_prs: list[PrRecord],
) -> BoardDrift:
    drift = BoardDrift(board_path=str(board_path))
    text = board_path.read_text(encoding="utf-8", errors="replace")
    sections = parse_board_sections(text)

    pr_by_num = {p.number: p for p in gh_prs}
    open_pr_nums_live = {p.number for p in gh_prs if p.state == "OPEN"}

    listed_open: set[int] = set()
    for lineno, line in sections.get("Open PRs", []):
        for match in PR_REF_RE.finditer(line):
            num = int(match.group(1))
            listed_open.add(num)
            rec = pr_by_num.get(num)
            if rec and rec.state != "OPEN":
                drift.stale_open_prs.append(
                    {
                        "number": num,
                        "line": lineno,
                        "state": rec.state,
                        "title": rec.title,
                    }
                )
            elif not rec and num in git_merged_prs:
                drift.stale_open_prs.append(
                    {
                        "number": num,
                        "line": lineno,
                        "state": "MERGED",
                        "title": f"commit {git_merged_prs[num][:8]}",
                    }
                )

    for num in sorted(open_pr_nums_live - listed_open):
        rec = pr_by_num[num]
        drift.missing_open_prs.append(
            {
                "number": num,
                "branch": rec.head_ref,
                "title": rec.title,
            }
        )

    for section_name in ("Now", "Next"):
        for lineno, line in sections.get(section_name, []):
            for match in PR_REF_RE.finditer(line):
                num = int(match.group(1))
                rec = pr_by_num.get(num)
                if rec and rec.state != "OPEN":
                    drift.stale_active_refs.append(
                        {
                            "section": section_name,
                            "number": num,
                            "line": lineno,
                            "state": rec.state,
                        }
                    )
                elif not rec and num in git_merged_prs:
                    drift.stale_active_refs.append(
                        {
                            "section": section_name,
                            "number": num,
                            "line": lineno,
                            "state": "MERGED",
                        }
                    )
    return drift


def prune_worktrees(
    repo: Path,
    audits: list[WorktreeAudit],
    apply_changes: bool,
) -> list[dict[str, Any]]:
    actions: list[dict[str, Any]] = []
    for audit in audits:
        if not audit.eligible_for_prune:
            continue
        if not apply_changes:
            actions.append(
                {
                    "action": "dry-run-remove",
                    "path": audit.path,
                    "branch": audit.branch,
                    "size_bytes": audit.size_bytes,
                }
            )
            continue

        # Re-verify cleanliness immediately before removal so no concurrent edit is lost.
        dirty, untracked = count_porcelain_status(Path(audit.path))
        if dirty > 0 or untracked > 0:
            actions.append(
                {
                    "action": "refused",
                    "path": audit.path,
                    "reason": f"became dirty before removal ({dirty} modified, {untracked} untracked)",
                }
            )
            continue

        res = run_cmd(["git", "worktree", "remove", audit.path], cwd=repo)
        if res.returncode != 0:
            actions.append(
                {
                    "action": "error",
                    "path": audit.path,
                    "reason": res.stderr.strip() or f"exit {res.returncode}",
                }
            )
            continue

        branch_deleted = False
        if audit.branch:
            b_res = run_cmd(["git", "branch", "-D", audit.branch], cwd=repo)
            branch_deleted = b_res.returncode == 0
        actions.append(
            {
                "action": "removed",
                "path": audit.path,
                "branch": audit.branch,
                "branch_deleted": branch_deleted,
                "size_bytes": audit.size_bytes,
            }
        )
    return actions


def print_human_report(
    repo: Path,
    base_ref: str,
    gh_error: str | None,
    audits: list[WorktreeAudit],
    board_drift: BoardDrift | None,
    prune_requested: bool,
    apply_changes: bool,
    prune_actions: list[dict[str, Any]],
) -> None:
    print(f"=== Workspace Sync ({repo}) against {base_ref} ===")
    if gh_error:
        print(f"Warning: gh pr list unavailable ({gh_error}); using git log only.")

    total_bytes = sum(a.size_bytes for a in audits)
    eligible = [a for a in audits if a.eligible_for_prune]
    recoverable_bytes = sum(a.size_bytes for a in eligible)

    print(
        f"\nWorktrees ({len(audits)} linked, total {format_bytes(total_bytes)}, "
        f"{len(eligible)} safe to prune, {format_bytes(recoverable_bytes)} recoverable):"
    )
    if not audits:
        print("  (none)")
    for a in audits:
        pr_tag = f" PR #{a.pr_number}" if a.pr_number else ""
        branch_tag = a.branch if a.branch else "(detached)"
        verdict = "PRUNABLE" if a.eligible_for_prune else "KEEP"
        reason_str = "" if a.eligible_for_prune else f" [{'; '.join(a.refusal_reasons)}]"
        print(
            f"  [{verdict:8s}] {a.name:<28s} {format_bytes(a.size_bytes):>10s}  "
            f"{a.status:<20s}{pr_tag:<9s} {branch_tag}{reason_str}"
        )

    if board_drift is not None:
        print(f"\nBoard drift ({board_drift.board_path}):")
        clean = (
            not board_drift.stale_open_prs
            and not board_drift.missing_open_prs
            and not board_drift.stale_active_refs
        )
        if clean:
            print("  No drifted PR entries detected.")
        for item in board_drift.stale_open_prs:
            print(
                f"  [STALE Open PR]   #{item['number']} (line {item['line']}): "
                f"{item['state']} ({item['title']})"
            )
        for item in board_drift.missing_open_prs:
            print(
                f"  [MISSING Open PR] #{item['number']}: {item['branch']} ({item['title']})"
            )
        for item in board_drift.stale_active_refs:
            print(
                f"  [STALE {item['section']}] #{item['number']} (line {item['line']}): "
                f"{item['state']}"
            )

    if prune_requested:
        mode = "APPLY" if apply_changes else "DRY-RUN"
        print(f"\nPrune ({mode}):")
        if not prune_actions:
            print("  No eligible worktrees to prune.")
        for act in prune_actions:
            size_note = (
                f" ({format_bytes(act['size_bytes'])})" if "size_bytes" in act else ""
            )
            reason_note = f" - {act['reason']}" if "reason" in act else ""
            print(f"  {act['action']:15s} {act['path']}{size_note}{reason_note}")
        if not apply_changes and prune_actions:
            print("  Re-run with `--prune --apply` to remove the listed worktrees.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Check worktree merge state, disk usage, and optional board PR drift."
    )
    parser.add_argument("--repo", help="Path inside the target git repository.")
    parser.add_argument("--base", default="origin/main", help="Base ref (default: origin/main).")
    parser.add_argument(
        "--board",
        default=os.environ.get("PRISM_BOARD_FILE"),
        help="Optional markdown board file to check for drifted PR references.",
    )
    parser.add_argument(
        "--worktree-root",
        help="Directory whose child worktrees are eligible for pruning (default: <repo>/target/worktrees).",
    )
    parser.add_argument(
        "--prune",
        action="store_true",
        help="Prune safe merged worktrees (defaults to dry-run unless --apply is also set).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=True,
        help="Preview prune actions without deleting anything (default).",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Execute worktree removal when combined with --prune.",
    )
    parser.add_argument(
        "--no-gh",
        action="store_true",
        help="Skip gh pr list queries and rely on git log only.",
    )
    parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        repo = resolve_main_repo(args.repo)
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    worktree_root = (
        Path(args.worktree_root).resolve()
        if args.worktree_root
        else (repo / "target" / "worktrees").resolve()
    )

    wt_res = run_cmd(["git", "worktree", "list", "--porcelain"], cwd=repo)
    if wt_res.returncode != 0:
        print(f"Error listing worktrees: {wt_res.stderr.strip()}", file=sys.stderr)
        return 1

    all_wts = parse_worktree_porcelain(wt_res.stdout)
    linked_wts = [w for w in all_wts if Path(w.path).resolve() != repo.resolve()]

    git_merged_prs = load_git_merged_prs(repo, args.base)
    if args.no_gh:
        gh_prs: list[PrRecord] = []
        gh_error: str | None = "skipped (--no-gh)"
    else:
        gh_prs, gh_error = load_gh_prs(repo)

    prs_by_branch: dict[str, list[PrRecord]] = {}
    for pr in gh_prs:
        prs_by_branch.setdefault(pr.head_ref, []).append(pr)

    audits = [
        evaluate_worktree(repo, wt, worktree_root, args.base, prs_by_branch)
        for wt in linked_wts
    ]

    board_drift: BoardDrift | None = None
    if args.board:
        board_path = Path(args.board)
        if not board_path.is_absolute():
            board_path = (repo / board_path).resolve()
        if board_path.is_file():
            board_drift = audit_board(board_path, git_merged_prs, gh_prs)
        else:
            print(f"Warning: board file not found: {board_path}", file=sys.stderr)

    apply_changes = bool(args.prune and args.apply)
    prune_actions: list[dict[str, Any]] = []
    if args.prune:
        prune_actions = prune_worktrees(repo, audits, apply_changes=apply_changes)

    if args.json:
        payload = {
            "repo": str(repo),
            "base": args.base,
            "gh_error": gh_error,
            "worktrees": [asdict(a) for a in audits],
            "recoverable_bytes": sum(a.size_bytes for a in audits if a.eligible_for_prune),
            "board_drift": asdict(board_drift) if board_drift else None,
            "prune_actions": prune_actions,
            "dry_run": not apply_changes,
        }
        print(json.dumps(payload, indent=2))
    else:
        print_human_report(
            repo=repo,
            base_ref=args.base,
            gh_error=gh_error,
            audits=audits,
            board_drift=board_drift,
            prune_requested=bool(args.prune),
            apply_changes=apply_changes,
            prune_actions=prune_actions,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
