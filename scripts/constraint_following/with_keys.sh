#!/usr/bin/env bash
# Run a command with the pipeline's API keys read from the macOS Keychain into its environment, never printed.
# Store a key once with:  security add-generic-password -a "$USER" -s NEBIUS_API_KEY -w
# A key the Keychain lacks stays unset, and the step that needs it stops naming it.
#   scripts/constraint_following/with_keys.sh python scripts/constraint_following/pipeline.py teacher --work <dir>
set -euo pipefail
for name in HF_TOKEN NEBIUS_API_KEY BASETEN_API_KEY OPENROUTER_API_KEY WHITECIRCLE_API_KEY; do
  if value=$(security find-generic-password -a "$USER" -s "$name" -w 2>/dev/null); then
    export "$name=$value"
  fi
done
exec "$@"
