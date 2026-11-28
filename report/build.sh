#!/usr/bin/env bash
# Build the report: pdflatex -> bibtex -> pdflatex x2.  TEXMFHOME on NFS stalls pdflatex; set LOCAL_TEX to a local copy.
set -euo pipefail
cd "$(dirname "$0")"
if [ -n "${LOCAL_TEX:-}" ]; then export TEXMFHOME="$LOCAL_TEX/texmf" TEXMFVAR="$LOCAL_TEX/texmf-var" TEXMFCONFIG="$LOCAL_TEX/texmf-config"; fi
pdflatex -interaction=nonstopmode -halt-on-error main.tex >/dev/null || { grep -n -A4 "^!" main.log | head -30; exit 1; }
bibtex main >/dev/null || { grep -i "error\|warning" main.blg | head; }
pdflatex -interaction=nonstopmode -halt-on-error main.tex >/dev/null
pdflatex -interaction=nonstopmode -halt-on-error main.tex | grep -E "Output written" || true
grep -E "Warning: (Citation|Reference).*undefined|Overfull \\\\hbox \([0-9]{2,}" main.log | sort -u || true
