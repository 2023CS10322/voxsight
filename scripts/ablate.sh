#!/usr/bin/env bash
# Starts a server per configuration and runs a one-round benchmark against it.
cd "$(dirname "$0")/.."
run() {  # name, env...
  name=$1; shift
  pkill -f voxsight.server; sleep 2
  env "$@" nohup .venv/bin/python -m voxsight.server > runs/server_$name.log 2>&1 &
  until curl -s -m 2 localhost:8000/health | grep -q '"ok":true'; do sleep 2; done
  .venv/bin/python bench/run_bench.py --name "$name" --rounds "${ROUNDS:-1}" --barge-runs 0 > runs/$name.out 2>&1
}
run ablation_no_keepwarm VOX_KEEPWARM_MS=0
run ablation_no_speculation VOX_SPECULATE_MS=320
pkill -f voxsight.server
