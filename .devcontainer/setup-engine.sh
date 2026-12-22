#!/usr/bin/env bash
set -eu
target="${ENGINE_DIR:-/workspaces/clash-battle-engine}"
repo=187Anton/clash-battle-engine-squads
if [ -e "$target" ]; then
    origin=$(git -C "$target" remote get-url origin 2>/dev/null || true)
    case "${origin%.git}" in
        "https://github.com/$repo"|"git@github.com:$repo") echo "Squads-Fork bereits vorhanden." ;;
        *) echo "Vorhandenen Ordner $target unverändert gelassen. Bitte den Ursprung der Engine prüfen." >&2; exit 1 ;;
    esac
else
    git clone "https://github.com/$repo.git" "$target"
fi
