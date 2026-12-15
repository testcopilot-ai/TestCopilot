#!/usr/bin/env bash
set -e

# Reconstructed full-cohort invocation.
# Not the recovered historical execution command.
# Requires the auto-code-rover environment and API credentials.

cd "$HOME/ScenarioGenerated/auto-code-rover"

: "${OPENAI_API_KEY:?Configure DeepSeek API credentials}"
export OPENAI_API_BASE="${OPENAI_API_BASE:-https://api.deepseek.com}"
export ACR_LITELLM_MODEL="${ACR_LITELLM_MODEL:-deepseek/deepseek-chat}"

RUN="$(mktemp -d "$PWD/reproduced_acr_50_XXXXXXXX")"

python direct_generate_tests.py \
  --dataset real_project_50_same191 \
  --metadata custom_acr_tasks/real_project_50_same191_acr_metadata.jsonl \
  --jsonl-out "$RUN/results.jsonl" \
  --py-out "$RUN/generated_tests" \
  --min-tests 14
