#!/usr/bin/env bash
cd "$(dirname "$0")/.."
# caffeinate keeps a laptop awake (sleep wrecks latency); ignored where missing.
exec ${CAFFEINATE:-$(command -v caffeinate || true)} .venv/bin/python -m voxsight.server
