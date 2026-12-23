#!/usr/bin/env bash
# Prints what the last CI run on this branch, or the run given, reported.
set -euo pipefail
repo=$(gh repo view --json nameWithOwner -q .nameWithOwner)
run=${1:-$(gh run list --branch "$(git branch --show-current)" --workflow ci.yml --limit 1 --json databaseId -q '.[0].databaseId')}
gh api "repos/$repo/actions/runs/$run/jobs" -q '.jobs[] | "\(.id)\t\(.status) \(.conclusion)\t\(.name)"' | while IFS=$'\t' read -r id state name; do
  echo "== $name: $state"
  gh api "repos/$repo/check-runs/$id/annotations" -q '.[] | select(.message | test("Node.js 20") | not) | "[\(.annotation_level)] \(.message)"'
done
