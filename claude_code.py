"""Run a task in Claude Code from ollama-web (/claude), unattended, and collect its answer.

On a Pinterest laptop Claude Code runs through `ai-sandbox claude` (or plain `claude` when already inside the
sandbox); elsewhere it's your own `claude` install. It runs with --dangerously-skip-permissions, as in your
usual Claude sessions, so it can edit files and run commands without asking; in ai-sandbox its network is
limited to the sandbox's proxy.
"""

import json
import os
import shutil
import signal
import subprocess
import tempfile
import time
from dataclasses import dataclass

# Set by Claude Code (or an outer session) for its own children; a nested `claude` would refuse to start.
CLAUDE_SESSION_ENV = ("CLAUDECODE", "CLAUDE_CODE_SESSION_ID", "CLAUDE_CODE_CHILD_SESSION", "CLAUDE_CODE_MESSAGING_SOCKET",
                      "CLAUDE_CODE_ENTRYPOINT", "CLAUDE_CODE_SESSION_ATTENDED")


class ClaudeCodeError(RuntimeError):
    pass


@dataclass
class ClaudeResult:
    answer: str
    session_id: str
    turns: int
    seconds: float
    cost_usd: float
    error: bool


def claude_command():
    """The command line that starts Claude Code here, or None if it isn't available."""
    if os.environ.get("AI_SANDBOX_ACTIVE") == "1" or not shutil.which("ai-sandbox"):
        return [shutil.which("claude")] if shutil.which("claude") else None
    return [shutil.which("ai-sandbox"), "-q", "claude"]


def describe_tool(name, args):
    """One short line for a tool Claude uses, e.g. 'Bash: git status'."""
    value = (args.get("command") or args.get("file_path") or args.get("path") or args.get("pattern")
             or args.get("url") or args.get("description") or args.get("query") or "")
    value = " ".join(str(value).split())
    return f"{name}: {value[:100]}" if value else name


def run(task, cwd, session_id=None, on_step=None):
    """Run task in Claude Code; on_step(text) is called for each tool it uses. Returns a ClaudeResult.

    Raises ClaudeCodeError if Claude Code can't start or ends without an answer. Ctrl-C stops Claude Code
    (its whole process group) and is raised again.
    """
    command = claude_command()
    if not command:
        raise ClaudeCodeError("Claude Code isn't installed here (no `claude` or `ai-sandbox` command)")
    args = [*command, "-p", task, "--output-format", "stream-json", "--verbose", "--dangerously-skip-permissions"]
    if session_id:
        args += ["--resume", session_id]
    env = {k: v for k, v in os.environ.items() if k not in CLAUDE_SESSION_ENV}
    start = time.monotonic()
    errors = tempfile.TemporaryFile("w+")  # not a pipe: a full stderr pipe would stall Claude Code
    proc = subprocess.Popen(args, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            stderr=errors, text=True, start_new_session=True)
    result = None
    try:
        for line in proc.stdout:
            try:
                event = json.loads(line)
            except ValueError:
                continue  # e.g. a line of ai-sandbox's own output
            if event.get("type") == "assistant" and on_step:
                for block in event.get("message", {}).get("content", []):
                    if block.get("type") == "tool_use":
                        on_step(describe_tool(block.get("name", "tool"), block.get("input") or {}))
            elif event.get("type") == "result":
                result = event
        proc.wait()
    except KeyboardInterrupt:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait()
        raise
    errors.seek(0)
    if result is None:
        problem = (errors.read().strip().splitlines() or [f"exit code {proc.returncode}"])[-1]
        raise ClaudeCodeError(f"Claude Code stopped without an answer: {problem}")
    return ClaudeResult(answer=(result.get("result") or "").strip(), session_id=result.get("session_id", ""),
                        turns=result.get("num_turns", 0), seconds=time.monotonic() - start,
                        cost_usd=result.get("total_cost_usd") or 0.0, error=bool(result.get("is_error")))
