#!/usr/bin/env python3
"""Refuse text that holds identifiers of a private workspace.

This repository is public. The experiments behind it run in a private workspace, and its job ids,
run ids, host, and user paths must not reach a commit. Cite a run by its name, and write a
placeholder in commands: `<run_id>`, `<job_id>`, `<experiment_id>`, `<workspace-url>`, `<user>`.

Modes:
    id_check.py staged          the added lines of the staged changes (the pre-commit hook)
    id_check.py message FILE    a commit message (the commit-msg hook)
    id_check.py tree [REV]      every file of a revision, HEAD by default
    id_check.py range A..B      the added lines and the messages of the commits of a range

What is refused (patterns only: nothing in this file names a real workspace):
    run-id      32 lowercase hex digits, alone or glued to a word (an MLflow run id), and a hex
                literal of 8 or more digits after `runs:/`
    short-id    8 to 31 hex digits cut with an ellipsis, the way a run id is usually
                shortened; a digest or a revision written this way goes into the allow list
    numeric-id  12 to 19 digits, alone or glued to a word (job, run, experiment, workspace ids);
                decimals, digests, and `.devN` version parts are not counted
    host        a host under databricks.com, azuredatabricks.net or databricksapps.com, other
                than the public sites
    org-id      `?o=<digits>` in a URL
    e-mail      an address at databricks.com (the attribution trailer's no-reply address passes)
    user-path   `/Users/<name>/...` and `/Workspace/Users/<address>/...` with a real name
    profile     a literal CLI profile name: `DATABRICKS_CONFIG_PROFILE=<name>`, `--profile <name>`,
                and `-p <name>` on a line with `databricks` or a YAML file
    index-host  in a lock file, a package URL on a host other than the public indexes
    listed      an exact string of the private list (below)

Two optional files change the result:
    <git dir>/info/id-denylist.txt   a private list, one string per line, never committed: known
                                     ids (also matched by their first 8 hex digits), profile and
                                     host names. A match is always refused.
    .githooks/id-allow.txt           tokens the patterns should let through, one per line.

Exit status: 0 when nothing is found, 1 otherwise. `git commit --no-verify` skips the hooks.
"""

import os
import re
import subprocess
import sys

PUBLIC_HOSTS = {
    "www.databricks.com",
    "docs.databricks.com",
    "kb.databricks.com",
    "community.databricks.com",
}
INDEX_HOSTS = {
    "pypi.org",
    "files.pythonhosted.org",
    "download.pytorch.org",
    "github.com",
    "raw.githubusercontent.com",
    "huggingface.co",
}
TRAILER_ADDRESS = "no-reply@databricks.com"
PLACEHOLDER_NAMES = {"you", "me", "name", "user", "username", "shared"}

HOST = re.compile(
    r"(?i)(?<![a-z0-9.-])((?:[a-z0-9-]+\.)+(?:databricks\.com|azuredatabricks\.net"
    r"|databricksapps\.com))(?![a-z0-9-])"
)
EMAIL = re.compile(r"(?i)[a-z0-9._%+-]+@(?:[a-z0-9-]+\.)*databricks\.com(?![a-z0-9-])")
ORG = re.compile(r"[?&]o=[0-9]{6,}")
USER_PATH = re.compile(r"/(Workspace/)?(?:Users|Repos)/([^\s/<>\"'`{}$*()\[\],;:]+)(/?)")
HEX_RUN = re.compile(r"[0-9a-f]{8,}")
RUNS_URI = re.compile(r"runs:/([0-9a-f]{8,})")
SHORT_HEX = re.compile(r"(?<![0-9a-f])([0-9a-f]{8,31})(?:…|\.\.\.)")
PROFILE = re.compile(
    r"(?:DATABRICKS_CONFIG_PROFILE=|--profile[ =]|(?<![\w-])-p )[\"']?([A-Za-z0-9][A-Za-z0-9_.-]*)"
)
PROFILE_LINE = re.compile(r"databricks|\.ya?ml\b|--profile|DATABRICKS_CONFIG_PROFILE")
DIGIT_RUN = re.compile(r"(?<![0-9])[0-9]{12,19}(?![0-9])")
ANY_DIGIT_RUN = re.compile(r"[0-9]{6,}")
URL_HOST = re.compile(r"https?://([^/\s\"'<>]+)")
PRINTABLE = re.compile(rb"[\x20-\x7e\t]{6,}")
LOCK_NAMES = ("uv.lock", "poetry.lock", "pdm.lock", "Pipfile.lock")


class Lists:
    """The private deny list and the allow list."""

    def __init__(self, deny_lines=(), allow_lines=()):
        self.run_ids, self.prefixes, self.numbers, self.literals = set(), set(), set(), []
        for raw in deny_lines:
            s = raw.strip()
            if not s or s.startswith("#"):
                continue
            if re.fullmatch(r"[0-9a-f]{32}", s):
                self.run_ids.add(s)
                self.prefixes.add(s[:8])
            elif re.fullmatch(r"[0-9]{6,}", s):
                self.numbers.add(s)
            elif re.fullmatch(r"[0-9a-f]{8,31}", s):
                self.prefixes.add(s[:8])
            else:
                self.literals.append(s)
        self.number_lengths = sorted({len(n) for n in self.numbers}, reverse=True)
        self.allow = {s.strip() for s in allow_lines if s.strip() and not s.startswith("#")}


def is_lock_file(path):
    return os.path.basename(path or "") in LOCK_NAMES


def _digest_around(line, start, end):
    """True when the digits at [start, end) sit inside a long lowercase hex string."""
    a, b = start, end
    while a > 0 and line[a - 1] in "0123456789abcdef":
        a -= 1
    while b < len(line) and line[b] in "0123456789abcdef":
        b += 1
    return b - a >= 20 and re.search(r"[a-f]", line[a:b]) is not None


def find(line, lists, path=None, binary=False):
    """The (rule, token) pairs found in one line of text."""
    out = []
    lock = is_lock_file(path)

    def add(rule, token):
        if token not in lists.allow and (rule, token) not in out:
            out.append((rule, token))

    for m in HOST.finditer(line):
        if m.group(1).lower() not in PUBLIC_HOSTS:
            add("host", m.group(1))
    for m in EMAIL.finditer(line):
        if m.group(0).lower() != TRAILER_ADDRESS:
            add("e-mail", m.group(0))
    for m in ORG.finditer(line):
        add("org-id", m.group(0))
    for m in USER_PATH.finditer(line):
        workspace, name, slash = m.groups()
        if "@" in name:
            add("user-path", m.group(0))
        elif not workspace and slash and name.lower() not in PLACEHOLDER_NAMES:
            add("user-path", m.group(0))
    if lock:
        for m in URL_HOST.finditer(line):
            if m.group(1).lower() not in INDEX_HOSTS:
                add("index-host", m.group(1))
    if PROFILE_LINE.search(line):
        for m in PROFILE.finditer(line):
            if m.group(1) != "DEFAULT":
                add("profile", m.group(1))
    if not binary:
        if not lock:
            for m in SHORT_HEX.finditer(line):
                if re.search(r"[a-f]", m.group(1)):
                    add("short-id", m.group(1))
        for m in RUNS_URI.finditer(line):
            add("run-id", m.group(0))
        for m in HEX_RUN.finditer(line):
            if 32 <= len(m.group(0)) <= 39:
                add("run-id", m.group(0))
        for m in DIGIT_RUN.finditer(line):
            s, e = m.span()
            before, after = line[max(0, s - 5) : s], line[e : e + 2]
            if before.endswith(".") or re.match(r"\.[0-9]|[eE][-+0-9]", after):
                continue  # a decimal or a float
            if re.search(r"(?:dev|post)$", before) or _digest_around(line, s, e):
                continue
            if re.fullmatch(r"[1-9]0+", m.group(0)):
                continue  # a round number
            add("numeric-id", m.group(0))

    # The private list: always refused, and matched as substrings so that an id glued to a word
    # (`workspace<id>`, `task<id>`) is still found.
    def listed(token):
        if (("listed", token)) not in out:
            out.append(("listed", token))

    for lit in lists.literals:
        if lit in line:
            listed(lit)
    if lists.numbers:
        for m in ANY_DIGIT_RUN.finditer(line):
            run = m.group(0)
            for n in lists.number_lengths:
                for i in range(len(run) - n + 1):
                    if run[i : i + n] in lists.numbers:
                        listed(run[i : i + n])
    if lists.prefixes and not lock:
        for m in HEX_RUN.finditer(line):
            run = m.group(0)
            for i in range(len(run) - 31):
                if run[i : i + 32] in lists.run_ids:
                    listed(run[i : i + 32])
            if len(run) <= 31 and run[:8] in lists.prefixes:
                listed(run)
    return out


# ---- reading from git ----


def git(*args, text=True, check=True):
    r = subprocess.run(["git", *args], capture_output=True, check=check)
    return r.stdout.decode("utf-8", "replace") if text else r.stdout


def git_dir(common=True):
    flag = "--git-common-dir" if common else "--git-dir"
    return git("rev-parse", "--path-format=absolute", flag).strip()


def load_lists():
    def lines(path):
        try:
            with open(path, encoding="utf-8") as f:
                return f.read().splitlines()
        except OSError:
            return []

    here = os.path.dirname(os.path.abspath(__file__))
    try:
        top = git("rev-parse", "--show-toplevel").strip()
        deny = lines(os.path.join(git_dir(), "info", "id-denylist.txt"))
    except (subprocess.CalledProcessError, OSError):
        top, deny = "", []
    allow = lines(os.path.join(here, "id-allow.txt"))
    if top:
        allow += lines(os.path.join(top, ".githooks", "id-allow.txt"))
    return Lists(deny, allow)


def scan_text(text, where, lists, path, findings, first_line=1):
    for i, line in enumerate(text.split("\n")):
        for rule, token in find(line, lists, path):
            findings.append((f"{where}:{first_line + i}", rule, token))


def scan_blob(data, where, lists, path, findings):
    """A whole file: every line of a text file, the printable strings of a binary one."""
    if b"\0" in data[:8192]:
        for chunk in PRINTABLE.findall(data):
            for rule, token in find(chunk.decode("latin-1"), lists, path, binary=True):
                findings.append((where + " (binary)", rule, token))
    else:
        scan_text(data.decode("utf-8", "replace"), where, lists, path, findings)


def scan_diff(diff, lists, findings, read_blob, label=""):
    """The added lines of a unified diff (made with --unified=0), and the names of its files."""
    path, new_line, left_old, left_new, binary_paths = None, 0, 0, 0, []
    for line in diff.split("\n"):
        if left_old or left_new:  # inside a hunk
            if line.startswith("+") and left_new:
                for rule, token in find(line[1:], lists, path):
                    findings.append((f"{label}{path}:{new_line}", rule, token))
                new_line += 1
                left_new -= 1
            elif line.startswith("-") and left_old:
                left_old -= 1
            continue  # "\ No newline at end of file" and anything else
        if line.startswith("+++ "):
            path = line[4:].strip()
            path = path[2:] if path.startswith("b/") else path
            if path != "/dev/null":
                for rule, token in find(path, lists):
                    findings.append((label + path + " (file name)", rule, token))
        elif line.startswith("@@ "):
            m = re.match(r"@@ -\d+(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", line)
            left_old = int(m.group(1)) if m.group(1) is not None else 1
            new_line = int(m.group(2))
            left_new = int(m.group(3)) if m.group(3) is not None else 1
        elif line.startswith("Binary files ") and line.endswith(" differ"):
            m = re.search(r" and b/(.+) differ$", line)
            if m:
                binary_paths.append(m.group(1))
    for p in binary_paths:
        data = read_blob(p)
        if data is not None:
            scan_blob(data, label + p, lists, p, findings)


DIFF_ARGS = ["--unified=0", "--no-color", "--no-ext-diff", "--no-renames", "--diff-filter=ACM"]


def check_staged(lists):
    findings = []

    def read(path):
        return subprocess.run(["git", "show", ":" + path], capture_output=True).stdout

    scan_diff(git("diff", "--cached", *DIFF_ARGS), lists, findings, read)
    return findings


def check_message(path, lists):
    with open(path, encoding="utf-8", errors="replace") as f:
        text = f.read()
    comment = git("config", "--get", "core.commentChar", check=False).strip()
    comment = comment if len(comment) == 1 else "#"
    kept = []
    for line in text.split("\n"):
        if line.startswith(comment + " ------------------------ >8"):
            break  # everything below the scissors line is the diff of `git commit -v`
        if not line.startswith(comment):
            kept.append(line)
    findings = []
    scan_text("\n".join(kept), "commit message", lists, None, findings)
    return findings


def check_tree(rev, lists):
    findings = []
    entries = [e for e in git("ls-tree", "-r", "-z", rev).split("\0") if e]
    proc = subprocess.Popen(
        ["git", "cat-file", "--batch"], stdin=subprocess.PIPE, stdout=subprocess.PIPE
    )
    for entry in entries:
        meta, path = entry.split("\t", 1)
        mode, kind, sha = meta.split()
        for rule, token in find(path, lists):
            findings.append((path + " (file name)", rule, token))
        if kind != "blob" or mode == "120000":
            continue
        proc.stdin.write(sha.encode() + b"\n")
        proc.stdin.flush()
        size = int(proc.stdout.readline().split()[2])
        data = proc.stdout.read(size)
        proc.stdout.read(1)
        scan_blob(data, path, lists, path, findings)
    proc.stdin.close()
    proc.wait()
    return findings


def check_range(rng, lists):
    findings = []
    for commit in git("rev-list", "--reverse", rng).split():
        short = commit[:9]

        def read(path, commit=commit):
            r = subprocess.run(["git", "show", f"{commit}:{path}"], capture_output=True)
            return r.stdout if r.returncode == 0 else None

        diff = git("show", "--format=", "-m", "--first-parent", *DIFF_ARGS, commit)
        scan_diff(diff, lists, findings, read, label=short + " ")
        scan_text(
            git("log", "-1", "--format=%B", commit), short + " message", lists, None, findings
        )
    return findings


def report(findings, what):
    if not findings:
        return 0
    width = max(len(w) for w, _, _ in findings)
    print(
        f"id-check: {len(findings)} identifier(s) of a private workspace in {what}:",
        file=sys.stderr,
    )
    for where, rule, token in findings[:60]:
        print(f"  {where:<{width}}  {rule:<10}  {token}", file=sys.stderr)
    if len(findings) > 60:
        print(f"  ... and {len(findings) - 60} more", file=sys.stderr)
    print(
        "Write a run name or a placeholder instead (<run_id>, <job_id>, <experiment_id>,\n"
        "<workspace-url>, <user>). A token that is not an identifier goes into\n"
        ".githooks/id-allow.txt (never one reported as `listed`).",
        file=sys.stderr,
    )
    return 1


def main(argv):
    mode = argv[0] if argv else "staged"
    lists = load_lists()
    if mode == "staged":
        return report(check_staged(lists), "the staged changes")
    if mode == "message" and len(argv) == 2:
        return report(check_message(argv[1], lists), "the commit message")
    if mode == "tree" and len(argv) <= 2:
        rev = argv[1] if len(argv) == 2 else "HEAD"
        return report(check_tree(rev, lists), rev)
    if mode == "range" and len(argv) == 2:
        return report(check_range(argv[1], lists), argv[1])
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
