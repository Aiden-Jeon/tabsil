#!/bin/sh
# Installs the identifier check as this clone's pre-commit and commit-msg hooks.
#
#     sh .githooks/install.sh
#
# The files are copied into <git dir>/hooks, which every worktree of the clone shares, so the
# check runs on any branch, also on one that does not have this folder. Run it again after
# id_check.py or id-allow.txt changes. A machine-wide core.hooksPath takes the place of
# <git dir>/hooks unless its hooks call the repository's own, so check `git config core.hooksPath`.
set -e
src=$(cd "$(dirname "$0")" && pwd)
dst=$(git rev-parse --path-format=absolute --git-common-dir)/hooks
mkdir -p "$dst"
for hook in pre-commit commit-msg; do
    if [ -e "$dst/$hook" ] && ! grep -q "id_check.py" "$dst/$hook"; then
        echo "install.sh: $dst/$hook is another hook; add a call to id_check.py to it by hand" >&2
        exit 1
    fi
done
cp "$src/id_check.py" "$src/id-allow.txt" "$src/pre-commit" "$src/commit-msg" "$dst/"
chmod +x "$dst/pre-commit" "$dst/commit-msg"
echo "installed the identifier check into $dst"
