#!/usr/bin/env bash
# Fetch or verify the shared contract_compat helper and its test vectors at a contract tag.
# ADR 0003 in medtech-telemetry-contract. No-op while the tag has no helpers/ directory.
#
#   contract_helper_sync.sh fetch  <tag> <helper_dest> <vectors_dest>   copy into the repo
#   contract_helper_sync.sh verify <tag> <helper_dest> <vectors_dest>   fail if the repo differs
set -euo pipefail

mode="${1:?mode: fetch|verify}"
tag="${2:?contract tag, e.g. v3.1.0}"
helper_dest="${3:?helper destination}"
vectors_dest="${4:?vectors destination}"
repo="chaithubk/medtech-telemetry-contract"

tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

fetch_file() { # <path in contract repo> <output file>
  gh api -H "Accept: application/vnd.github.raw" "repos/${repo}/contents/$1?ref=${tag}" > "$2" 2> "$tmp/error"
}

if ! fetch_file helpers/python/contract_compat.py "$tmp/helper.py"; then
  # Only a missing file means "nothing to sync". Any other API error must not pass.
  if ! grep -q "HTTP 404" "$tmp/error"; then
    echo "::error::Could not read ${repo}@${tag}: $(cat "$tmp/error")"
    exit 1
  fi
  echo "No helpers/ at ${tag}; skipping helper ${mode}."
  exit 0
fi
fetch_file helpers/vectors/version-compat.json "$tmp/vectors.json" \
  || { echo "::error::helpers/vectors/version-compat.json missing at ${tag}"; exit 1; }

case "$mode" in
  fetch)
    mkdir -p "$(dirname "$helper_dest")" "$(dirname "$vectors_dest")"
    cp "$tmp/helper.py" "$helper_dest"
    cp "$tmp/vectors.json" "$vectors_dest"
    echo "Vendored helper and vectors from ${tag}."
    ;;
  verify)
    status=0
    cmp -s "$tmp/helper.py" "$helper_dest" || { echo "::error::${helper_dest} differs from ${repo}@${tag}"; status=1; }
    cmp -s "$tmp/vectors.json" "$vectors_dest" || { echo "::error::${vectors_dest} differs from ${repo}@${tag}"; status=1; }
    [ "$status" -eq 0 ] && echo "Helper and vectors match ${tag}."
    exit "$status"
    ;;
  *) echo "unknown mode: $mode" >&2; exit 2 ;;
esac
