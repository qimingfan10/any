#!/usr/bin/env bash
set -euo pipefail

# Create a single-commit anonymous branch from current working tree.
# Usage:
#   scripts/make_anonymous_snapshot.sh [branch_name]
# Example:
#   scripts/make_anonymous_snapshot.sh anon-main

BRANCH_NAME="${1:-anon-main}"
CURRENT_BRANCH="$(git rev-parse --abbrev-ref HEAD)"

if [[ -n "$(git status --porcelain)" ]]; then
  echo "[INFO] working tree has changes; tracked-file changes will be included"
fi

if git show-ref --verify --quiet "refs/heads/${BRANCH_NAME}"; then
  echo "[FAIL] branch ${BRANCH_NAME} already exists"
  exit 1
fi

git checkout --orphan "${BRANCH_NAME}"
git add -u
if [[ -f scripts/anonymity_preflight.sh ]]; then
  git add scripts/anonymity_preflight.sh
fi
if [[ -f scripts/make_anonymous_snapshot.sh ]]; then
  git add scripts/make_anonymous_snapshot.sh
fi
git commit -m "Initial anonymous snapshot" --author="Anonymous <anonymous@users.noreply.github.com>"

echo "[OK] created ${BRANCH_NAME}"
echo "Next steps:"
echo "1) create a new anonymous GitHub repository"
echo "2) git remote add origin https://github.com/<anon-user>/<anon-repo>.git"
echo "3) git push -u origin ${BRANCH_NAME}"
echo "4) optional: rename branch to main on remote"
echo "To return: git checkout ${CURRENT_BRANCH}"
