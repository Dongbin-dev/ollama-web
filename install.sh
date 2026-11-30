#!/bin/sh
# Sets up ollama-web on a Mac: the Ollama app, Python 3.10+, the model, and the `ollama-web` alias.
# Safe to run again: each step is skipped when it's already done.
#
#   ./install.sh               # default model: qwen3.8:27b-mlx on Apple silicon, qwen3.8:27b elsewhere
#   ./install.sh MODEL         # e.g. qwen3.5:9b on a 16 GB laptop
#   ./install.sh --dry-run     # only print what it would do
set -e
dir=$(cd "$(dirname "$0")" && pwd)
dry=""
if [ "$1" = "--dry-run" ]; then dry=1; shift; fi
run() { echo "+ $*" >&2; [ -n "$dry" ] || "$@"; }

if [ -n "$1" ]; then
  model=$1
elif [ "$(uname -m)" = "arm64" ]; then
  model=qwen3.8:27b-mlx  # MLX build: faster on Apple silicon
else
  model=qwen3.8:27b
fi
ram_gb=$(( $(sysctl -n hw.memsize) / 1073741824 ))
case "$model" in
  qwen3.8:27b*) if [ "$ram_gb" -lt 32 ]; then
    echo "This Mac has ${ram_gb} GB of memory; the 27B model needs about 32 GB. Pass a smaller model,"
    echo "e.g. ./install.sh qwen3.5:9b (16 GB) or ./install.sh qwen3.5:4b (8 GB)."
    exit 1
  fi ;;
esac

command -v brew >/dev/null || { echo "Install Homebrew first: https://brew.sh"; exit 1; }

if [ -d /Applications/Ollama.app ]; then echo "Ollama app: already installed"
else run brew install --cask ollama-app; fi

python_ok() {
  for p in python3.14 python3.13 python3.12 python3.11 python3.10 python3; do
    command -v "$p" >/dev/null 2>&1 && "$p" -c 'import sys; sys.exit(sys.version_info < (3, 10))' 2>/dev/null && return 0
  done
  return 1
}
if python_ok; then echo "Python 3.10+: already installed"
else run brew install python; fi

if ! curl -s -m 2 http://127.0.0.1:11434/api/version >/dev/null; then
  run open -g -a Ollama  # starts its server; afterwards the app starts at login
  if [ -z "$dry" ]; then
    i=0
    until curl -s -m 2 http://127.0.0.1:11434/api/version >/dev/null; do
      i=$((i + 1)); [ "$i" -lt 60 ] || { echo "Ollama didn't start; open the Ollama app and run this again"; exit 1; }
      sleep 1
    done
  fi
fi

ollama=$(command -v ollama || echo /Applications/Ollama.app/Contents/Resources/ollama)
if "$ollama" list 2>/dev/null | awk 'NR > 1 {print $1}' | grep -qx "$model"; then echo "$model: already downloaded"
else run "$ollama" pull "$model"; fi  # ~18 GB for the 27B models

line="alias ollama-web=$dir/ollama-web"
if grep -qs "^alias ollama-web=" "$HOME/.zshrc"; then echo "alias: already in ~/.zshrc"
else echo "+ add to ~/.zshrc: $line"; [ -n "$dry" ] || printf '\n# Local Ollama chat with MCP tools\n%s\n' "$line" >> "$HOME/.zshrc"; fi

# Creates .venv and installs requirements.txt on the first run.
run "$dir/ollama-web" --help >/dev/null

# Pages that need JavaScript or block simple readers open in a real browser: Google Chrome if installed,
# else Playwright's own Chromium (~200 MB download).
if [ -d "/Applications/Google Chrome.app" ]; then echo "Browser for web pages: Google Chrome"
else run "$dir/.venv/bin/playwright" install chromium; fi

# The model's diagrams of boxes and arrows are laid out by Graphviz (without it, it draws them as SVG).
if command -v dot >/dev/null; then echo "Graphviz: already installed"
else run brew install graphviz; fi

# Reading GitHub pull requests uses the GitHub CLI with your own sign-in.
if command -v gh >/dev/null; then echo "GitHub CLI: already installed"
else run brew install gh; fi
gh auth status >/dev/null 2>&1 || echo "To let it read GitHub pull requests, sign in once: gh auth login"
[ "$model" = qwen3.8:27b-mlx ] || echo "Note: $model isn't the default; start it with: ollama-web --model $model"
echo "Done. Open a new terminal and run: ollama-web"
