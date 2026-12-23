#!/usr/bin/env bash
# Fetches/checks out the pinned llama.cpp revision cortex-inference builds against.
#
# The native bridge (core/inference/llama/src/main/cpp/llama_session.cpp) uses
# llama.cpp's `common` chat-template API, including `media_marker` on
# common_chat_session_params (added upstream 2026-12 by
# "server, chat: mark media using jinja bitmask (#33555)"). Building against an
# older checkout fails with "no member named 'media_marker'", and newer
# checkouts may rename the API again — hence the pin instead of a floating
# clone. Bump LLAMA_CPP_REVISION deliberately, together with a native build.
#
# Run once after cloning (third_party/llama.cpp is git-ignored):
#   ./scripts/fetch-llama.sh
set -euo pipefail

# Upgraded 2026-12-20 from 62e9a6c (2026-12-10) to master 07fd344e1 (2026-12-20),
# 200 commits ahead. Needed for Qwen4-35B-A3B work: Vulkan IQ1/IQ2 integer-dot
# matmul (#34096), qwen4exp PLE metadata fix (#34916), NextN hidden-state split
# (#34462). qwen4exp arch (PR #33626) and the APIs this bridge uses
# (media_marker, lazy_mode, moe_cache_size, tensor_buft_overrides) verified
# present at this revision. Re-verify before the next bump.
LLAMA_CPP_REVISION="44907cc3e49109ad957ce53cf5a2c1e1d4598c77"
REPO_URL="https://github.com/ggml-org/llama.cpp"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="$ROOT/third_party/llama.cpp"

if [[ ! -d "$DEST/.git" ]]; then
    echo "Cloning llama.cpp into $DEST"
    git clone --filter=blob:none "$REPO_URL" "$DEST"
fi

CURRENT="$(git -C "$DEST" rev-parse HEAD 2>/dev/null || true)"
if [[ "$CURRENT" != "$LLAMA_CPP_REVISION" ]]; then
    echo "Checking out pinned llama.cpp revision ${LLAMA_CPP_REVISION:0:12}"
    git -C "$DEST" fetch origin "$LLAMA_CPP_REVISION" || git -C "$DEST" fetch origin
    git -C "$DEST" checkout --force "$LLAMA_CPP_REVISION"
fi
# Reset tracked files to the pinned revision so patches apply cleanly and idempotently.
git -C "$DEST" reset --hard "$LLAMA_CPP_REVISION" >/dev/null

# Apply Cortex patches on top of the pinned upstream tree (tracked in patches/llama.cpp).
PATCH_DIR="$ROOT/patches/llama.cpp"
if [[ -d "$PATCH_DIR" ]]; then
    shopt -s nullglob
    for patch in "$PATCH_DIR"/*.patch; do
        echo "Applying llama.cpp patch: $(basename "$patch")"
        git -C "$DEST" apply "$patch"
    done
    shopt -u nullglob
fi

echo "llama.cpp ready at ${LLAMA_CPP_REVISION:0:12}: $DEST"
