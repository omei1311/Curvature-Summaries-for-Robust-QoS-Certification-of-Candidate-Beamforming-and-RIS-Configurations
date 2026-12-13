#!/usr/bin/env bash
set -euo pipefail

# Usage: bash scripts/build.sh [main.tex]
# Optional: TECTONIC_PATH=/path/to/tectonic bash scripts/build.sh
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
workspace_root="$(cd -- "$project_root/../.." && pwd)"
workspace_compiler="$workspace_root/tmp/latex_toolchain/tectonic/tectonic"
compiler="${TECTONIC_PATH:-}"
if [[ -z "$compiler" ]] && command -v tectonic >/dev/null 2>&1; then
  compiler="$(command -v tectonic)"
fi
if [[ -z "$compiler" && -f "$workspace_compiler" ]]; then
  compiler="$workspace_compiler"
fi
if [[ -z "$compiler" && -f "${workspace_compiler}.exe" ]]; then
  compiler="${workspace_compiler}.exe"
fi
if [[ -n "$compiler" && ! -f "$compiler" ]]; then
  echo "TECTONIC_PATH does not name a file: $compiler" >&2
  exit 1
fi
if [[ -z "$compiler" ]] && ! command -v latexmk >/dev/null 2>&1; then
  echo 'No compiler found. Set TECTONIC_PATH, add tectonic to PATH, or install latexmk and a TeX distribution.' >&2
  exit 1
fi
if [[ -d "$workspace_root/tmp/latex_toolchain/cache" ]]; then
  export TECTONIC_CACHE_DIR="$workspace_root/tmp/latex_toolchain/cache"
else
  export TECTONIC_CACHE_DIR="$project_root/.cache/tectonic"
fi
cd -- "$project_root"
mkdir -p build
if [[ $# -eq 0 ]]; then
  set -- main.tex supplement.tex
fi
requested=("$@")
sequence=("$@")
for target in "${requested[@]}"; do
  if [[ "$target" == main.tex || "$target" == supplement.tex ]]; then
    requested=(main.tex supplement.tex)
    sequence=(main.tex supplement.tex main.tex supplement.tex)
    break
  fi
done
for target in "${sequence[@]}"; do
  [[ -f "$target" ]] || { echo "Missing LaTeX entry: $target" >&2; exit 1; }
  if [[ -n "$compiler" ]]; then
    "$compiler" --untrusted --keep-logs --keep-intermediates --outdir build "$target"
  else
    latexmk -pdf -interaction=nonstopmode -halt-on-error -file-line-error -outdir=build "$target"
  fi
  stem="$(basename -- "$target" .tex)"
  if [[ "$stem" == main || "$stem" == supplement ]]; then
    mkdir -p crossrefs
    { printf '\\relax\n\\HyperFirstAtBeginDocument{}\n'; grep '^\\newlabel{' "build/$stem.aux"; } > "crossrefs/$stem.aux"
  fi
done
for target in "${requested[@]}"; do
  stem="$(basename -- "$target" .tex)"
  [[ -f "build/$stem.pdf" ]] || { echo "Missing output: build/$stem.pdf" >&2; exit 1; }
  if grep -Eq 'There were undefined references|There were undefined citations|Citation .* undefined|Reference .* undefined|LABELS NOT IMPORTED' "build/$stem.log"; then
    echo "Unresolved references remain in build/$stem.log" >&2; exit 1
  fi
  if [[ -f "build/$stem.blg" ]] && grep -Eiq 'There (was|were) [1-9][0-9]* error message|You can.t pop an empty literal stack|I couldn.t open' "build/$stem.blg"; then
    echo "BibTeX reported errors in build/$stem.blg" >&2; exit 1
  fi
  cp -- "build/$stem.pdf" "$stem.pdf"
  printf 'Built %s.pdf with resolved internal and external references.\n' "$stem"
done
