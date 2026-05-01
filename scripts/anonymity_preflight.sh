#!/usr/bin/env bash
set -euo pipefail

ROOT="${1:-.}"
cd "$ROOT"

fail=0
RG_ARGS=(--hidden --glob '!.git' --glob '!.omx/**' --glob '!scripts/anonymity_preflight.sh')

echo "[1/6] check git remote"
if git remote -v | rg -n 'qimingfan10|users\.noreply\.github\.com|<REAL_NAME>|luoyu' >/tmp/anon_remote_scan.txt; then
  echo "[FAIL] remote may expose identity"
  cat /tmp/anon_remote_scan.txt
  fail=1
else
  echo "[OK] no obvious personal remote string"
fi

echo "[2/6] check tracked content: usernames"
if rg -n "${RG_ARGS[@]}" 'qimingfan10|<REAL_NAME>|haoboyuan|luoyu' . >/tmp/anon_user_scan.txt; then
  echo "[FAIL] username/identity markers found"
  head -n 80 /tmp/anon_user_scan.txt
  fail=1
else
  echo "[OK] no username markers"
fi

echo "[3/6] check tracked content: emails"
if rg -n "${RG_ARGS[@]}" '[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}' . \
  | rg -v 'anonymous@example\.com|anonymous@users\.noreply\.github\.com|example\.com|no-reply@example\.com' >/tmp/anon_email_scan.txt; then
  echo "[FAIL] non-anonymous emails found"
  head -n 80 /tmp/anon_email_scan.txt
  fail=1
else
  echo "[OK] no non-anonymous emails"
fi

echo "[4/6] check absolute paths"
if rg -n "${RG_ARGS[@]}" '/home/ubuntu|/mnt/sda1/luoyu|/DATA/COLA/luoyu' . >/tmp/anon_path_scan.txt; then
  echo "[FAIL] absolute local paths found"
  head -n 80 /tmp/anon_path_scan.txt
  fail=1
else
  echo "[OK] no local absolute paths"
fi

echo "[5/6] check git author history"
if git log --format='%an <%ae>' | rg -n -v 'Anonymous <anonymous@users\.noreply\.github\.com>' >/tmp/anon_author_scan.txt; then
  echo "[WARN] commit history has non-anonymous authors"
  head -n 20 /tmp/anon_author_scan.txt
  fail=1
else
  echo "[OK] history authors look anonymous"
fi

echo "[6/6] check sensitive archives"
for z in $(find . -type f \( -name '*.zip' -o -name '*.pt' -o -name '*.pth' -o -name '*.ckpt' \)); do
  echo "[INFO] found binary artifact: $z"
done

if [[ "$fail" -ne 0 ]]; then
  echo "\nAnonymity preflight: FAILED"
  exit 1
fi

echo "\nAnonymity preflight: PASSED"
