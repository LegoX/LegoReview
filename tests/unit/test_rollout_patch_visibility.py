"""Execute the actual teacher setup command with mixed file changes."""
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_plain_diff_covers_added_deleted_modified_and_ignored_files(tmp_path):
    source = tmp_path / "source"
    source.mkdir()

    def git(*args):
        return subprocess.check_output(["git", "-C", str(source), *args], text=True)

    git("init", "-q")
    git("config", "user.name", "Fixture")
    git("config", "user.email", "fixture@example.invalid")
    (source / "existing.py").write_text("x = 1\n")
    (source / "deleted.py").write_text("x = 2\n")
    (source / ".gitignore").write_text("ignored.py\n")
    git("add", ".")
    git("commit", "-qm", "base")
    base = git("rev-parse", "HEAD").strip()
    (source / "existing.py").write_text("x = 3\n")
    (source / "deleted.py").unlink()
    (source / "new space.py").write_text("x = 4\n")
    (source / "ignored.py").write_text("x = 5\n")
    git("add", "--all", "--force")
    patch = tmp_path / "pr.diff"
    patch.write_text(git("diff", "--cached", "--binary"))
    work = tmp_path / "work"
    template = (ROOT / "templates/openhands_codereview/environment/Dockerfile")
    command = template.read_text().split("RUN ", 1)[1]
    command = command.format(repo="fixture/repo", checkout_commit=base)
    command = command.replace('"https://github.com/fixture/repo.git"', str(source))
    command = command.replace("/workspace", str(work))
    command = command.replace("/tmp/pr.diff", str(patch))
    command = command.replace("/tmp/review-new-files", str(tmp_path / "new-files"))
    # Docker's inherited WORKDIR is /workspace before RUN executes.
    work.mkdir()
    subprocess.run(["sh", "-c", command], cwd=work, check=True, capture_output=True)
    assert subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=work, text=True
    ).strip() == base
    names = subprocess.check_output(
        ["git", "diff", "--name-only"], cwd=work, text=True
    ).splitlines()
    assert set(names) == {"existing.py", "deleted.py", "new space.py", "ignored.py"}
    assert (work / "ignored.py").read_text() == "x = 5\n"
    assert not (work / "deleted.py").exists()
    assert not subprocess.check_output(["git", "diff", "--cached"], cwd=work)
