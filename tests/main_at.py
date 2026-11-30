"""Runs ollama_web.main() against a fake Ollama with all its files in a test folder.

    main_at.py OLLAMA_URL DATA_DIR [ollama-web arguments...]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import ollama_web  # noqa: E402

url, data, *args = sys.argv[1:]
data = Path(data)
ollama_web.OLLAMA_HOST = url
ollama_web.DATA_DIR, ollama_web.CHATS_DIR, ollama_web.HISTORY_FILE = data, data / "chats", data / "history"
ollama_web.NOTES_FILE, ollama_web.UNDO_DIR = data / "notes.md", data / "undo"
sys.argv = ["ollama-web", *args]
ollama_web.main()
