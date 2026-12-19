"""Unit tests for scripts/sync_workspace.py."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import sync_workspace as sw  # noqa: E402


def git(cwd: Path, *args: str) -> str:
    res = subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        check=True,
    )
    return res.stdout.strip()


class SyncWorkspaceTests(unittest.TestCase):
    def test_parse_worktree_porcelain(self) -> None:
        sample = (
            "worktree /repo\n"
            "HEAD 1111111111111111111111111111111111111111\n"
            "branch refs/heads/main\n\n"
            "worktree /repo/target/worktrees/foo\n"
            "HEAD 2222222222222222222222222222222222222222\n"
            "branch refs/heads/feat/foo\n\n"
            "worktree /repo/target/worktrees/detached\n"
            "HEAD 3333333333333333333333333333333333333333\n"
            "detached\n"
        )
        wts = sw.parse_worktree_porcelain(sample)
        self.assertEqual(len(wts), 3)
        self.assertEqual(wts[1].branch, "feat/foo")
        self.assertTrue(wts[2].detached)
        self.assertIsNone(wts[2].branch)

    def test_audit_board_detects_stale_and_missing_prs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            board = Path(tmp) / "board.md"
            board.write_text(
                "# Board\n\n"
                "## Now\n"
                "- Item referencing #100\n\n"
                "## Open PRs\n"
                "- **#100** (`feat/merged`): already merged\n"
                "- **#101** (`feat/open`): still open\n",
                encoding="utf-8",
            )
            prs = [
                sw.PrRecord(100, "MERGED", "feat/merged", "aaa", "merged pr"),
                sw.PrRecord(101, "OPEN", "feat/open", "bbb", "open pr"),
                sw.PrRecord(102, "OPEN", "feat/new", "ccc", "missing open pr"),
            ]
            drift = sw.audit_board(board, {100: "aaaa1111"}, prs)
            self.assertEqual([x["number"] for x in drift.stale_open_prs], [100])
            self.assertEqual([x["number"] for x in drift.missing_open_prs], [102])
            self.assertEqual([x["number"] for x in drift.stale_active_refs], [100])

    def test_prune_refuses_dirty_untracked_and_unpushed_worktrees(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            repo.mkdir()
            git(repo, "init", "-b", "main")
            git(repo, "config", "user.email", "test@example.com")
            git(repo, "config", "user.name", "Test User")
            (repo / "a.txt").write_text("base\n", encoding="utf-8")
            git(repo, "add", "a.txt")
            git(repo, "commit", "-m", "chore: initial commit")
            base_sha = git(repo, "rev-parse", "HEAD")

            wt_root = repo / "target" / "worktrees"
            wt_root.mkdir(parents=True)

            # 1. Clean ancestor worktree -> eligible
            clean_wt = wt_root / "clean-merged"
            git(repo, "worktree", "add", "-b", "chore/clean", str(clean_wt), "main")

            # 2. Dirty modified file -> refused
            dirty_wt = wt_root / "dirty-mod"
            git(repo, "worktree", "add", "-b", "chore/dirty", str(dirty_wt), "main")
            (dirty_wt / "a.txt").write_text("modified\n", encoding="utf-8")

            # 3. Untracked file -> refused
            untracked_wt = wt_root / "has-untracked"
            git(repo, "worktree", "add", "-b", "chore/untracked", str(untracked_wt), "main")
            (untracked_wt / "stray.txt").write_text("untracked\n", encoding="utf-8")

            # 4. Unpushed commit -> refused
            unpushed_wt = wt_root / "has-unpushed"
            git(repo, "worktree", "add", "-b", "chore/unpushed", str(unpushed_wt), "main")
            (unpushed_wt / "b.txt").write_text("new\n", encoding="utf-8")
            git(unpushed_wt, "add", "b.txt")
            git(unpushed_wt, "commit", "-m", "feat: local commit")

            # 5. Squash-merged PR with matching head_oid -> eligible
            squash_wt = wt_root / "squash-merged"
            git(repo, "worktree", "add", "-b", "chore/squash", str(squash_wt), "main")
            (squash_wt / "c.txt").write_text("squash\n", encoding="utf-8")
            git(squash_wt, "add", "c.txt")
            git(squash_wt, "commit", "-m", "feat: squash commit")
            squash_sha = git(squash_wt, "rev-parse", "HEAD")

            prs_by_branch = {
                "chore/squash": [
                    sw.PrRecord(200, "MERGED", "chore/squash", squash_sha, "squash pr")
                ]
            }

            wts = sw.parse_worktree_porcelain(git(repo, "worktree", "list", "--porcelain"))
            linked = [w for w in wts if Path(w.path).resolve() != repo.resolve()]
            audits = {
                a.name: a
                for a in (
                    sw.evaluate_worktree(repo, w, wt_root, base_sha, prs_by_branch)
                    for w in linked
                )
            }

            self.assertTrue(audits["clean-merged"].eligible_for_prune)
            self.assertTrue(audits["squash-merged"].eligible_for_prune)
            self.assertFalse(audits["dirty-mod"].eligible_for_prune)
            self.assertFalse(audits["has-untracked"].eligible_for_prune)
            self.assertFalse(audits["has-unpushed"].eligible_for_prune)

            # Dry-run removes nothing
            dry_actions = sw.prune_worktrees(repo, list(audits.values()), apply_changes=False)
            self.assertEqual(len(dry_actions), 2)
            self.assertTrue(clean_wt.exists())
            self.assertTrue(squash_wt.exists())

            # Apply removes only the two eligible worktrees
            apply_actions = sw.prune_worktrees(repo, list(audits.values()), apply_changes=True)
            self.assertEqual({a["action"] for a in apply_actions}, {"removed"})
            self.assertFalse(clean_wt.exists())
            self.assertFalse(squash_wt.exists())
            self.assertTrue(dirty_wt.exists())
            self.assertTrue(untracked_wt.exists())
            self.assertTrue(unpushed_wt.exists())


if __name__ == "__main__":
    unittest.main()
