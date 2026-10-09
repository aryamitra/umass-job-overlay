#!/bin/bash
# Copies frontend/ into the aryamitra.github.io repo (served at aryamitra.me/job-overlay/).
# Review and commit there afterwards; this script does not push.
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
site="${SITE_REPO:-$here/../aryamitra.github.io}"
[ -d "$site/.git" ] || { echo "Site repo not found at $site (set SITE_REPO)." >&2; exit 1; }

rsync -a --delete --exclude ".DS_Store" "$here/frontend/" "$site/job-overlay/"
echo "Copied frontend/ to $site/job-overlay/. Next:"
echo "  cd \"$site\" && git add job-overlay && git commit -m 'Update job overlay' && git push"
