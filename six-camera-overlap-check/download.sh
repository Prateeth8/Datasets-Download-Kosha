#!/bin/sh
# Download Super 6 sessions into /workspace/prateeth/six-cam-data/session<N>/ (run on the pod).
#   sh download.sh          both sessions (7.5 GB + 4.7 GB)
#   sh download.sh 2        session 2 only
#   DEST=/some/dir sh download.sh 1
# Safe to run again: files already complete are skipped, interrupted ones carry on.
set -e
BASE="https://takes.supersenses.io/v/6645de11953fa90c989c8f58f96c4aa4"
DEST="${DEST:-/workspace/prateeth/six-cam-data}"
[ $# -eq 0 ] && set -- 1 2
mkdir -p "$DEST"
cd "$DEST"
curl -fsSL -o get.sh "$BASE/get.sh"
curl -fsSL -o AGENTS.md "$BASE/AGENTS.md"
curl -fsSL -o index.json "$BASE/index.json"
for N in "$@"; do
  sh get.sh "$N"
done
du -sh "$DEST"/session* 2>/dev/null
