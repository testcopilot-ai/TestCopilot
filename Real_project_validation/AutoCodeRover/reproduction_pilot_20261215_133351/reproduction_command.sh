#!/usr/bin/env bash

conda activate auto-code-rover
cd ~/ScenarioGenerated/auto-code-rover

RUN="$PWD/reproduction_pilot_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$RUN"

python direct_generate_tests.py \
  --dataset real_project_50_same191 \
  --metadata custom_acr_tasks/real_project_50_same191_acr_metadata.jsonl \
  --jsonl-out "$RUN/pilot_results.jsonl" \
  --py-out "$RUN/generated_tests" \
  --min-tests 5 \
  --limit 2
