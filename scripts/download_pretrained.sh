#!/usr/bin/env bash
# Pretrained checkpoints for PURE / UBFC-rPPG cross-dataset experiments.
# These files are already bundled under ./pretrained/ in this repository.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${ROOT_DIR}/pretrained"

echo "============================================================"
echo " FC-TTA pretrained checkpoints (PURE / UBFC-rPPG)"
echo " Directory: ${OUT_DIR}"
echo "============================================================"
echo
echo "Expected files:"
echo "  - PURE_cross_FAN.pth"
echo "  - UBFC_cross_FAN.pth"
echo "  - PURE_cross_RhythmMamba.pth"
echo "  - UBFC_cross_RhythmMamba.pth"
echo
ls -lh "${OUT_DIR}"/*.pth 2>/dev/null || echo "No .pth files found in ${OUT_DIR}/"
