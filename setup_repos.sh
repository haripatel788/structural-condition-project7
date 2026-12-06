#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

REPOS=(
  "https://github.com/haripatel788/MixerCSeg.git"
  "https://github.com/haripatel788/MedCausalX.git"
  "https://github.com/haripatel788/StructuralVCR.git"
  "https://github.com/haripatel788/StructuralPrognosis.git"
)
BRANCH="structural-research"

for url in "${REPOS[@]}"; do
  name="$(basename "$url" .git)"
  if [[ -d "$name/.git" ]]; then
    echo "Updating $name ($BRANCH)..."
    git -C "$name" fetch origin "$BRANCH"
    git -C "$name" checkout "$BRANCH"
    git -C "$name" pull --ff-only origin "$BRANCH"
  else
    echo "Cloning $name ($BRANCH)..."
    git clone --branch "$BRANCH" "$url" "$name"
  fi
done

echo "All repositories ready on branch '$BRANCH'."
