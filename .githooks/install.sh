#!/bin/sh
# Installs the identifier check as this clone's pre-commit and commit-msg hooks.
#
#     sh .githooks/install.sh
#
# The files are copied into <git dir>/hooks, which every worktree of the clone shares, so the
# check runs on any branch, also on one that does not have this folder. Run it again after
# id_check.py or id-allow.txt changes. A hook of your own that calls id_check.py is left as it is.
set -e
src=$(cd "$(dirname "$0")" && pwd)
dst=$(git rev-parse --path-format=absolute --git-common-dir)/hooks
mkdir -p "$dst"
copy="id_check.py id-allow.txt"
for hook in pre-commit commit-msg; do
    if [ ! -e "$dst/$hook" ] || grep -q "^# id-check hook, written by install.sh" "$dst/$hook"; then
        copy="$copy $hook"
    elif grep -q "id_check.py" "$dst/$hook"; then
        echo "install.sh: kept $dst/$hook, a hook of your own that calls id_check.py" >&2
    else
        echo "install.sh: $dst/$hook is another hook; add a call to id_check.py to it by hand" >&2
        exit 1
    fi
done
for file in $copy; do
    cp "$src/$file" "$dst/$file"
done
chmod +x "$dst/pre-commit" "$dst/commit-msg"
echo "installed the identifier check into $dst"
other=$(git config --get core.hooksPath || true)
if [ -n "$other" ]; then
    echo "install.sh: core.hooksPath is set ($other): git runs the hooks of that folder, and" >&2
    echo "    these only if its hooks call the ones in $dst" >&2
fi
