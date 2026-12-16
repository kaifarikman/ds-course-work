#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
python3 delivery/build_chapters.py "$work/layout.json"
swift -module-cache-path "${SWIFT_MODULECACHE_PATH:-$work/modules}" delivery/chapters.swift "$work/layout.json" delivery/chapters.pdf
