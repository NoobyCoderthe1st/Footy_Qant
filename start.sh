#!/usr/bin/env bash
# Football Intelligence - Quant App

# Switch to the folder where this script is located
cd "$(dirname "${BASH_SOURCE[0]}")" || exit 1

# Show an error, wait for Enter if run in a terminal, then exit
fail() {
    local code="$1"
    shift
    printf '[ERROR] %s\n' "$@" >&2
    [ -t 0 ] && read -rp "Press Enter to continue..."
    exit "$code"
}

# Optional: load .env variables (skips comments, handles Windows line endings)
if [ -f .env ]; then
    while IFS= read -r line || [ -n "$line" ]; do
        line="${line%$'\r'}"
        [[ -z "$line" || "$line" == \#* || "$line" != *=* ]] && continue
        key="${line%%=*}"
        value="${line#*=}"
        key="${key#export }"
        # Remove one pair of surrounding quotes, if present
        if [[ "$value" == \"*\" || "$value" == \'*\' ]]; then
            value="${value:1:${#value}-2}"
        fi
        [[ "$key" =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]] && export "$key=$value"
    done < .env
fi

# Check that .venv exists
if [ ! -f .venv/bin/activate ]; then
    fail 1 "Virtual environment .venv not found in this folder." \
        "Create it with: python3 -m venv .venv" \
        "Then install dependencies: .venv/bin/pip install -r requirements.txt"
fi

source .venv/bin/activate

# Verify streamlit is installed inside the venv
if [ ! -x .venv/bin/streamlit ]; then
    fail 1 "Streamlit is not installed in .venv." \
        "Run: .venv/bin/pip install streamlit"
fi

echo "Starting Football Intelligence Quant App..."
streamlit run app.py --server.headless false
status=$?

# 130 means stopped with Ctrl+C, which is not an error
if [ "$status" -ne 0 ] && [ "$status" -ne 130 ]; then
    fail "$status" "Streamlit exited with an error."
fi
