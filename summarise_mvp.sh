#!/usr/bin/bash

set -euo pipefail

pdf="$1"
# https://huggingface.co/unsloth/Qwen3-4B-GGUF
model="llama.cpp/models/Qwen3-4B-UD-Q4_K_XL.gguf"

# https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF
# model="llama.cpp/models/gemma-4-E4B-it-Q4_K_M.gguf"
llama_bin="./llama.cpp/build/bin/llama-cli"

content=$(pdftotext "$pdf" -)

bulletpoint_num="5"
bp_flag=""

for arg in "$@"; do
    if [ "$arg" == "-bp" ]; then
        bp_flag="1"
        continue
    fi

    if [ ! -z "$bp_flag" ] && [ "$bp_flag" -eq "1" ]; then
        bulletpoint_num=$arg
        bp_flag="0"
    fi
done

# Input only 6000 characters. Chunk later
summary_title="Summary of "$1""
prompt="Summarize the following document in "$bulletpoint_num" bullet points in the foramt "$summary_title": \n\n ${content:0:6000}"

# -n is the number of tokens
# --temp is the unpredictability/"creativity of the llm", the lower the less possibility of hallucinations,
# good for tasks requiring precision
# 
output=$("$llama_bin" -m "$model" \
        -p "$prompt"\
        --no-display-prompt \
        --log-disable \
        -rea off \
        -st \
        --no-reasoning-preserve \
        -n 6000 \
        --temp 0.3)

echo "$summary_title"
echo "$output" | sed -n -E '/^\s*([-*]|[0-9]+\.)\s+/p'