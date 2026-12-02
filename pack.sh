#!/bin/sh
# Packs ollama-web for another Mac: ~/Desktop/ollama-web.tgz (the project with its git history, without .venv,
# logs and scratch files). Copy it over (AirDrop, ...), then on the other Mac:
#
#   mkdir -p ~/code && tar xzf ~/Downloads/ollama-web.tgz -C ~/code && ~/code/ollama-web/install.sh
#
#   ./pack.sh [FILE]     # default ~/Desktop/ollama-web.tgz
set -e
dir=$(cd "$(dirname "$0")" && pwd)
out=${1:-$HOME/Desktop/ollama-web.tgz}
tar czf "$out" -C "$(dirname "$dir")" --exclude .venv --exclude logs --exclude scratch --exclude __pycache__ \
  --exclude .DS_Store "$(basename "$dir")"
echo "Packed $(du -h "$out" | cut -f1 | tr -d ' ') into $out"
echo "On the other Mac, after copying it to Downloads:"
echo "  mkdir -p ~/code && tar xzf ~/Downloads/$(basename "$out") -C ~/code && ~/code/ollama-web/install.sh"
