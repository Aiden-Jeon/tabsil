"""The identifier check of `.githooks/id_check.py`.

Every identifier here is put together at run time, so that this file passes the check itself.
"""

import importlib.util
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / ".githooks" / "id_check.py"
_spec = importlib.util.spec_from_file_location("id_check", SCRIPT)
id_check = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(id_check)

RUN_ID = "0a1b2c3d" * 4  # the shape of an MLflow run id
JOB_ID = "123456789" + "012345"
HOST = "my-workspace.cloud." + "databricks" + ".com"
ADDRESS = "someone@" + "databricks" + ".com"
HOME = "/Users/" + "alice.kim"
ELLIPSIS = "…"


def rules(line, lists=None, path=None):
    return [rule for rule, _ in id_check.find(line, lists or id_check.Lists(), path)]


@pytest.mark.parametrize(
    "line, rule",
    [
        (f"evaluation run `{RUN_ID}`", "run-id"),
        (f"smoke native{RUN_ID} passed", "run-id"),
        (f"weights: runs:/{RUN_ID[:8]}/model/final.pt", "run-id"),
        (f"the control (`{RUN_ID[:8]}{ELLIPSIS}`)", "short-id"),
        (f"the control ({RUN_ID[:8]}...)", "short-id"),
        (f"job `{JOB_ID}` ended", "numeric-id"),
        (f"on workspace{JOB_ID}, serverless", "numeric-id"),
        (f"on workspace{JOB_ID}77, serverless", "numeric-id"),  # 20 hex digits with the word's end
        (f"added{JOB_ID} to the table", "numeric-id"),
        (f"job dev{JOB_ID}", "numeric-id"),
        (f"logs/stdout.{JOB_ID}.txt", "numeric-id"),
        (f'"task_run_id": {JOB_ID},', "numeric-id"),
        (f"https://{HOST}/jobs/1", "host"),
        ("https://adb-1." + "azuredatabricks" + ".net/", "host"),
        (f"https://x/?o={JOB_ID[:8]}#job/1", "org-id"),
        (f"experiment /Users/{ADDRESS}/project", "e-mail"),
        ("folder /Users/" + ADDRESS.replace("@", "%40") + "/project", "e-mail"),
        (f"/Workspace/Users/{ADDRESS}/project", "user-path"),
        (f"cache in {HOME}/.cache/x", "user-path"),
        (f'HOME="{HOME}"', "user-path"),
        (f"cd {HOME}", "user-path"),
        ("DATABRICKS_CONFIG_PROFILE=" + "my-profile mlflow ui", "profile"),
        ('os.environ["DATABRICKS_CONFIG_PROFILE"] = "' + 'my-profile"', "profile"),
        ("databricks air run -p " + "my-profile -f train.yaml", "profile"),
        ("air logs -p " + "my-profile", "profile"),
        ('WorkspaceClient(profile="' + 'my-profile")', "profile"),
        ('mlflow.set_tracking_uri("databricks' + '://my-profile")', "profile"),
    ],
)
def test_refused(line, rule):
    assert rule in rules(line)


@pytest.mark.parametrize(
    "line",
    [
        "evaluation run `<run_id>`, job <job_id>, on <workspace-url>",
        "weights: runs:/<run_id>/model/final.pt",
        "commit " + "0a1b2c3d" * 5,  # a 40-digit commit hash
        "sha256:" + "0a1b2c3d" * 8,
        "sha256:" + "0a1b2c3d" + JOB_ID + "0a1b2c3d" * 5,  # a digest with a long run of digits
        "loss 0." + JOB_ID,  # a decimal
        "lr " + JOB_ID + "e-05",
        "tabarena==0.1.1.dev" + "2026103111" + "4042",
        "budget 1" + "0" * 12,  # a round number
        "see https://docs.databricks.com/aws/en/mlflow/",
        "Co-authored-by: Isaac <no-reply@" + "databricks" + ".com>",
        "experiment `/Users/<user>/project`, folder /Workspace/Users/<user>/project",
        "the /Users/ folder, /Users/you, /Users/$USER/x",
        "DATABRICKS_CONFIG_PROFILE=<workspace> MLFLOW_TRACKING_URI=databricks",
        "databricks air run -p <workspace> -f train.yaml",
        "mkdir -p some-output-folder",
        "mkdir -p outputs && cp train.yaml outputs/",
        "git log -p train.yaml",
        "revision 0a1b2c3 of the Space",
    ],
)
def test_passes(line):
    assert rules(line) == []


def test_lock_file_hosts():
    public = 'sdist = { url = "https://files.pythonhosted.org/packages/ab/x.tar.gz" }'
    proxy = 'sdist = { url = "https://pypi-proxy.example.internal/packages/ab/x.tar.gz" }'
    assert rules(public, path="uv.lock") == []
    assert rules(proxy, path="uv.lock") == ["index-host"]
    assert rules(proxy, path="README.md") == []


def test_allow_list_and_private_list():
    token = RUN_ID[:8]
    line = f"weights digest `{token}{ELLIPSIS}`"
    assert rules(line, id_check.Lists(allow_lines=[token])) == []
    # a listed id is refused where no pattern sees it, also glued to a word and cut short
    private = id_check.Lists(deny_lines=[RUN_ID, JOB_ID[:9], "my-profile"], allow_lines=[token])
    assert rules(f"the task{JOB_ID[:9]} of run {token}", private) == ["listed", "listed"]
    assert rules(f"stage2-seed{token}, native{token}", private) == ["listed"]
    assert rules("profile `my-profile`", private) == ["listed"]
    assert rules(line, private) == ["listed"]


def test_a_long_line_is_read_in_linear_time():
    start = time.monotonic()
    assert rules("0a1b2c3d" * 20000 + " see docs.databricks.com") == []
    assert time.monotonic() - start < 2


def git(repo, *args, **kwargs):
    env = dict(
        os.environ,
        GIT_CONFIG_GLOBAL=os.devnull,
        GIT_CONFIG_NOSYSTEM="1",
        GIT_AUTHOR_NAME="t",
        GIT_AUTHOR_EMAIL="t@example.org",
        GIT_COMMITTER_NAME="t",
        GIT_COMMITTER_EMAIL="t@example.org",
    )
    return subprocess.run(
        ["git", *args], cwd=repo, env=env, capture_output=True, text=True, **kwargs
    )


def check(repo, *args, **variables):
    env = dict(
        os.environ,
        GIT_CONFIG_GLOBAL=os.devnull,
        GIT_CONFIG_NOSYSTEM="1",
        GIT_AUTHOR_NAME="t",
        GIT_AUTHOR_EMAIL="t@example.org",
        GIT_COMMITTER_NAME="t",
        GIT_COMMITTER_EMAIL="t@example.org",
    )
    env.pop("GIT_EDITOR", None)
    env.update(variables)
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args], cwd=repo, env=env, capture_output=True, text=True
    )


def test_hooks_on_a_repository(tmp_path):
    git(tmp_path, "init", "-q", "-b", "main", check=True)
    doc = tmp_path / "results.md"
    doc.write_text("# Results\n\nNothing yet.\n")
    git(tmp_path, "add", "results.md", check=True)
    assert check(tmp_path, "staged").returncode == 0
    git(tmp_path, "commit", "-q", "-m", "first", check=True)

    # an added line with an identifier is refused, with its file and line
    doc.write_text(f"# Results\n\nNothing yet.\nJob `{JOB_ID}` on {HOST}.\n")
    git(tmp_path, "add", "results.md", check=True)
    result = check(tmp_path, "staged")
    assert result.returncode == 1
    assert "results.md:4" in result.stderr and JOB_ID in result.stderr and HOST in result.stderr

    # a binary file is read for hosts and addresses
    (tmp_path / "plot.bin").write_bytes(b"\x00\x01" + f"made on {HOST}".encode() + b"\x00")
    doc.write_text("# Results\n\nNothing yet.\nJob `<job_id>`.\n")
    git(tmp_path, "add", "-A", check=True)
    result = check(tmp_path, "staged")
    assert result.returncode == 1 and "plot.bin (binary)" in result.stderr
    git(tmp_path, "rm", "-q", "--cached", "plot.bin", check=True)
    assert check(tmp_path, "staged").returncode == 0

    # committed anyway: tree and range find it
    git(tmp_path, "commit", "-q", "-m", f"Record run {RUN_ID}", check=True)
    assert check(tmp_path, "tree").returncode == 0
    result = check(tmp_path, "range", "HEAD~1..HEAD")
    assert result.returncode == 1 and "message" in result.stderr


def test_commit_message(tmp_path):
    git(tmp_path, "init", "-q", "-b", "main", check=True)
    message = tmp_path / "MSG"
    message.write_text(f"Record run {RUN_ID}\n")
    assert check(tmp_path, "message", str(message)).returncode == 1

    # written in the editor: comment lines and the diff of `commit -v` are not part of it
    message.write_text(
        f"Record the run\n\n# run {RUN_ID}\n"
        f"# {'-' * 24} >8 {'-' * 24}\n# Do not modify or remove the line above.\n{HOST}\n"
    )
    assert check(tmp_path, "message", str(message), GIT_EDITOR="vi").returncode == 0
    # given with -m or -F (git then sets GIT_EDITOR=":"): git keeps every line
    result = check(tmp_path, "message", str(message), GIT_EDITOR=":")
    assert result.returncode == 1 and RUN_ID in result.stderr and HOST in result.stderr

    # the addresses of the author and the committer are published with the commit
    message.write_text("Record the run\n")
    assert check(tmp_path, "message", str(message)).returncode == 0
    result = check(tmp_path, "message", str(message), GIT_AUTHOR_EMAIL=ADDRESS)
    assert result.returncode == 1 and "author or committer" in result.stderr


def test_staged_changes_in_every_form(tmp_path):
    git(tmp_path, "init", "-q", "-b", "main", check=True)
    (tmp_path / "a.txt").write_text("".join(f"line {i}\n" for i in range(1, 21)))
    (tmp_path / "link").symlink_to("a.txt")
    git(tmp_path, "add", "-A", check=True)
    git(tmp_path, "commit", "-q", "-m", "first", check=True)

    def staged():
        git(tmp_path, "add", "-A", check=True)
        result = check(tmp_path, "staged")
        git(tmp_path, "reset", "-q", "--hard", check=True)
        git(tmp_path, "clean", "-q", "-f", "-d", check=True)
        return result

    # the names of a binary file and of an empty file
    (tmp_path / f"run_{RUN_ID}.png").write_bytes(b"\x89PNG\x00\x01\x02")
    (tmp_path / f"job_{JOB_ID}.done").write_text("")
    result = staged()
    assert result.returncode == 1
    assert f"run_{RUN_ID}.png (file name)" in result.stderr
    assert f"job_{JOB_ID}.done (file name)" in result.stderr

    # a symbolic link replaced by a file, and a link whose target is a home folder
    (tmp_path / "link").unlink()
    (tmp_path / "link").write_text(f"Job {JOB_ID}.\n")
    assert staged().returncode == 1
    (tmp_path / "data").symlink_to(HOME + "/data")
    assert staged().returncode == 1

    # the diff settings of the clone do not change what is read
    for setting in ("diff.interHunkContext=5", "diff.noprefix=true", "diff.mnemonicPrefix=true"):
        name, value = setting.split("=")
        git(tmp_path, "config", name, value, check=True)
        lines = [f"line {i}\n" for i in range(1, 21)]
        lines[2], lines[5] = "changed 3\n", "changed 6\n"
        (tmp_path / "a.txt").write_text("".join(lines))
        (tmp_path / "z.txt").write_text("\n" * 7 + f"Job {JOB_ID}.\n")
        (tmp_path / "plöt.bin").write_bytes(b"\x00\x01" + f"made on {HOST}".encode() + b"\x00")
        result = staged()
        assert result.returncode == 1, setting
        assert "z.txt:8 " in result.stderr, setting
        assert ".bin (binary)" in result.stderr and HOST in result.stderr, setting
        git(tmp_path, "config", "--unset", name, check=True)


def test_tree_and_range(tmp_path):
    git(tmp_path, "init", "-q", "-b", "main", check=True)
    (tmp_path / "a.txt").write_text("nothing\n")
    git(tmp_path, "add", "-A", check=True)
    git(tmp_path, "commit", "-q", "-m", "first", check=True)
    assert check(tmp_path, "tree").returncode == 0

    # the target of a symbolic link is content
    (tmp_path / "data").symlink_to(HOME + "/data")
    git(tmp_path, "add", "-A", check=True)
    git(tmp_path, "commit", "-q", "-m", "a link", check=True)
    assert check(tmp_path, "tree").returncode == 1
    assert check(tmp_path, "range", "HEAD~1..HEAD").returncode == 1

    # a commit whose author has a company address
    (tmp_path / "data").unlink()
    git(tmp_path, "add", "-A", check=True)
    git(tmp_path, "commit", "-q", "-m", "no link", check=True)
    assert check(tmp_path, "tree").returncode == 0
    assert check(tmp_path, "range", "HEAD~1..HEAD").returncode == 0
    git(tmp_path, "commit", "-q", "--amend", "--no-edit", f"--author=x <{ADDRESS}>", check=True)
    result = check(tmp_path, "range", "HEAD~1..HEAD")
    assert result.returncode == 1 and "author or committer" in result.stderr
