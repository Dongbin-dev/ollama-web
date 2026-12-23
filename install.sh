#!/bin/sh
# Sets up ollama-web on a Mac: Homebrew, the Ollama app, Python 3.10+, the model, the `ollama-web` alias, voice
# input (the speech model and the microphone app), and Emacs (M-x ollama-web). See MANUAL.md.
# Safe to run again: each step is skipped when it's already done.
#
#   ./install.sh               # default model: muse-glimmer-1.5:30b-nvfp4 on Apple silicon,
#                              # muse-glimmer-1.5:30b elsewhere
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
  model=muse-glimmer-1.5:30b-nvfp4  # MLX build: faster on Apple silicon
else
  model=muse-glimmer-1.5:30b
fi
ram_gb=$(( $(sysctl -n hw.memsize) / 1073741824 ))
case "$model" in
  muse-glimmer-1.5:30b*) if [ "$ram_gb" -lt 32 ]; then
    echo "This Mac has ${ram_gb} GB of memory; the Muse Glimmer 1.5 model needs about 32 GB. Pass a smaller model,"
    echo "e.g. ./install.sh qwen3.5:9b (16 GB) or ./install.sh qwen3.5:4b (8 GB)."
    exit 1
  fi ;;
  qwen4:35b*) if [ "$ram_gb" -lt 48 ]; then
    echo "This Mac has ${ram_gb} GB of memory; the Qwen4 35B model needs about 48 GB. Pass a smaller model,"
    echo "e.g. ./install.sh (Glimmer 1.5, 32 GB), ./install.sh qwen3.5:9b (16 GB) or ./install.sh qwen3.5:4b (8 GB)."
    exit 1
  fi ;;
  qwen3.8:27b*) if [ "$ram_gb" -lt 32 ]; then
    echo "This Mac has ${ram_gb} GB of memory; the 27B model needs about 32 GB. Pass a smaller model,"
    echo "e.g. ./install.sh qwen3.5:9b (16 GB) or ./install.sh qwen3.5:4b (8 GB)."
    exit 1
  fi ;;
esac

brew_env() {  # Homebrew's own installer doesn't put brew on this shell's PATH
  for b in /opt/homebrew/bin/brew /usr/local/bin/brew; do
    if [ -x "$b" ]; then eval "$("$b" shellenv)"; return 0; fi
  done
  return 1
}
command -v brew >/dev/null || brew_env || true
if command -v brew >/dev/null; then echo "Homebrew: already installed"
else
  echo "Homebrew: installing it (it asks for your password, and installs Apple's command line tools)"
  if [ -n "$dry" ]; then echo "(--dry-run stops here: the rest needs Homebrew)"; exit 0; fi
  /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
  brew_env || { echo "Homebrew didn't install; see https://brew.sh"; exit 1; }
  line="eval \"\$($(command -v brew) shellenv)\""
  grep -qsF "$line" "$HOME/.zprofile" || printf '\n%s\n' "$line" >> "$HOME/.zprofile"  # for new terminals
fi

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
else run "$ollama" pull "$model"; fi  # ~19 GB for Muse Glimmer 1.5, ~36 GB for Qwen4 35B, ~18 GB for the 27B models

line="alias ollama-web='$dir/ollama-web'"
if grep -qs "^alias ollama-web=" "$HOME/.zshrc"; then echo "alias: already in ~/.zshrc"
else echo "+ add to ~/.zshrc: $line"; [ -n "$dry" ] || printf '\n# Local Ollama chat with MCP tools\n%s\n' "$line" >> "$HOME/.zshrc"; fi

# Creates .venv and installs requirements.txt on the first run.
run "$dir/ollama-web" --help >/dev/null

# Pages that need JavaScript or block simple readers open in Playwright's own Chromium (~200 MB; Google Chrome can't
# stand in on a company laptop whose settings stop programs from controlling it). The launcher installs it again when
# requirements.txt changes Playwright's version; this is for a .venv made before it did.
run "$dir/.venv/bin/playwright" install --only-shell chromium ||
  echo "  Couldn't get the browser for web pages (pages that need one won't open); run ./install.sh again later"

# The model's diagrams of boxes and arrows are laid out by Graphviz (without it, it draws them as SVG).
if command -v dot >/dev/null; then echo "Graphviz: already installed"
else run brew install graphviz; fi

# Reading GitHub pull requests uses the GitHub CLI with your own sign-in.
if command -v gh >/dev/null; then echo "GitHub CLI: already installed"
else run brew install gh; fi
gh auth status >/dev/null 2>&1 || echo "To let it read GitHub pull requests, sign in once: gh auth login"

# /claude hands tasks to Claude Code: `ai-sandbox claude` on a Pinterest laptop, else your own `claude`.
if command -v ai-sandbox >/dev/null || command -v claude >/dev/null; then echo "Claude Code: already installed"
else echo "For /claude (optional), install Claude Code and sign in once: https://claude.com/claude-code"; fi
# Voice input (F5): the speech model (874 MB) and the small app that records the microphone, ready before the
# first F5; and the voices that read answers aloud (~2 GB: a Python 3.12 of their own, Kokoro, Piper). The app is
# built with Apple's command line tools, which Homebrew installs.
# (/usr/bin/swiftc is there either way: a stub that asks for them.)
if xcode-select -p >/dev/null 2>&1; then
  run "$dir/.venv/bin/python" "$dir/voice.py" setup ||
    echo "  Voice isn't set up (the download or build failed); the rest works. Run ./install.sh again later"
else
  echo "Voice needs Apple's command line tools: a window opens to install them; run ./install.sh again after"
  run xcode-select --install || true
fi

# Emacs: M-x ollama-web opens the chat in vterm, never asking before changes.
init="$HOME/.emacs.d/init.el"
[ -f "$init" ] || [ ! -f "$HOME/.emacs" ] || init="$HOME/.emacs"
if grep -qs "ollama-web/emacs" "$init"; then echo "Emacs: already set up in $init"
  if grep -qs -- "--context [0-9]" "$init"; then
    echo "  Its ollama-web-command passes --context, which wins over /context: remove \"--context 131072\" there"
  fi
elif [ -f "$init" ] || [ -d "$HOME/.emacs.d" ]; then
  echo "+ add M-x ollama-web to $init"
  sed_dir=$(printf '%s' "$dir" | sed 's/[|&\\]/\\&/g')  # a | or & in the folder's name is literal
  [ -n "$dry" ] || sed "s|@DIR@|$sed_dir|g" >> "$init" <<'ELISP'

;; Local AI chat (@DIR@) in vterm: M-x ollama-web, ollama-web-send-region,
;; ollama-web-send-file. Added by its install.sh.
(let ((dir (expand-file-name "@DIR@/emacs")))
  (when (file-directory-p dir)
    (add-to-list 'load-path dir)
    (dolist (cmd '(ollama-web ollama-web-send-region ollama-web-send-file))
      (autoload cmd "ollama-web" nil t))
    (autoload 'ollama-web-show-picture "ollama-web")
    (setq ollama-web-command
          (concat (shell-quote-argument (expand-file-name "ollama-web" (file-name-directory dir)))
                  " --dangerously-skip-permissions"))
    (with-eval-after-load 'vterm
      (add-to-list 'vterm-eval-cmds '("ollama-web-show-picture" ollama-web-show-picture)))))
ELISP
else echo "Emacs: no ~/.emacs.d yet; to use M-x ollama-web, see MANUAL.md"; fi
if [ -d "$HOME/.emacs.d" ] && ! ls -d "$HOME"/.emacs.d/elpa/vterm-* >/dev/null 2>&1; then
  echo "Emacs needs the vterm package for M-x ollama-web: in Emacs, M-x package-install RET vterm"
fi

# Another model than ollama-web's default: chats start with it, as after /model NAME.
if [ "$model" != muse-glimmer-1.5:30b-nvfp4 ]; then
  run "$dir/.venv/bin/python" -c 'import sys; sys.path.insert(0, sys.argv[1]); import ollama_web
ollama_web.save_setting("model", sys.argv[2])' "$dir" "$model"
  echo "ollama-web starts with $model (/model NAME in the chat changes it)"
fi
echo "Done. In Emacs (restart it first): M-x ollama-web. In a new terminal: ollama-web"
