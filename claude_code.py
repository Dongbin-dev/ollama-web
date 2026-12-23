"""Run tasks in Claude Code from ollama-web (/claude), unattended, and collect its answers.

One Claude Code process serves a whole conversation (Conversation): each task is a message on its input, so Claude
Code starts (its hooks, MCP servers and ai-sandbox) once, not for every message, and its answer streams in.

On a Pinterest laptop Claude Code runs through `ai-sandbox claude` (or plain `claude` when already inside the
sandbox); elsewhere it's your own `claude` install. It runs with --dangerously-skip-permissions, as in your
usual Claude sessions, so it can edit files and run commands without asking; in ai-sandbox its network is
limited to the sandbox's proxy.
"""

import json
import os
import re
import shutil
import signal
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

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


# Where they're installed, for an Emacs started from the Dock: its PATH is only the system's.
INSTALL_DIRS = ("/usr/local/bin", "/opt/homebrew/bin", os.path.expanduser("~/.local/bin"),
                os.path.expanduser("~/.claude/local"))


def find(name):
    """The program name on PATH or where it is usually installed, or None."""
    return shutil.which(name) or shutil.which(name, path=os.pathsep.join(INSTALL_DIRS))


def claude_command():
    """The command line that starts Claude Code here, or None if it isn't available."""
    if os.environ.get("AI_SANDBOX_ACTIVE") == "1" or not find("ai-sandbox"):
        return [find("claude")] if find("claude") else None
    return [find("ai-sandbox"), "-q", "claude"]


SESSION_ID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")  # a Claude Code session ID


def session_exists(session_id):
    """Whether Claude Code has a saved conversation with this ID (session_id: a SESSION_ID), from any folder:
    --resume continues another folder's conversation too."""
    home = Path(os.environ.get("CLAUDE_CONFIG_DIR") or Path.home() / ".claude")
    return any((home / "projects").glob(f"*/{session_id}.jsonl"))


def describe_tool(name, args):
    """One short line for a tool Claude uses, e.g. 'Bash: git status'."""
    value = (args.get("command") or args.get("file_path") or args.get("path") or args.get("pattern")
             or args.get("url") or args.get("description") or args.get("query") or "")
    value = " ".join(str(value).split())
    return f"{name}: {value[:100]}" if value else name


class Conversation:
    """One Claude Code conversation, in one running Claude Code process (claude -p --input-format stream-json):
    each ask() is a message to it. The process starts at the first ask(), continuing session_id if there is one,
    and starts again (with --resume) if it stopped, e.g. after Ctrl-C, or for other rules."""

    def __init__(self, cwd, session_id=None):
        self.cwd, self.session_id = cwd, session_id
        self.proc = self.errors = None
        self.rules = ""  # what the running process got (--append-system-prompt)
        self.cost = 0.0  # the running process's cost so far: a result has the process's total, not the message's

    @property
    def running(self):
        return self.proc is not None and self.proc.poll() is None

    def start(self, rules=""):
        """Start the process now, if it isn't running with these rules, so it is ready by the next ask().
        Raises ClaudeCodeError if Claude Code isn't installed."""
        if not self.running or rules != self.rules:
            self.close()
            self._start(rules)

    def _start(self, rules):
        command = claude_command()
        if not command:
            raise ClaudeCodeError("Claude Code isn't installed here (no `claude` or `ai-sandbox` command)")
        args = [*command, "-p", "--input-format", "stream-json", "--output-format", "stream-json", "--verbose",
                "--include-partial-messages", "--dangerously-skip-permissions"]
        if self.session_id:
            args += ["--resume", self.session_id]
        if rules:
            args += ["--append-system-prompt", rules]
        env = {k: v for k, v in os.environ.items() if k not in CLAUDE_SESSION_ENV}
        self.errors = tempfile.TemporaryFile("w+")  # not a pipe: a full stderr pipe would stall Claude Code
        try:
            self.proc = subprocess.Popen(args, cwd=self.cwd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                         stderr=self.errors, text=True, errors="replace", start_new_session=True)
        except OSError as e:
            self.errors.close()
            self.errors = None
            raise ClaudeCodeError(f"couldn't start Claude Code: {e}") from None
        self.rules, self.cost = rules, 0.0

    def ask(self, task, rules="", on_step=None, on_text=None, on_thinking=None):
        """Send task to Claude Code as the next message, and return a ClaudeResult once it has answered.
        rules: added to Claude Code's system prompt (e.g. how to answer: ollama-web's claude-rules.md).
        on_step(text): a tool Claude uses. on_text(text), on_thinking(text): its answer and its thinking, as
        they are written.

        Raises ClaudeCodeError if Claude Code can't start or ends without an answer. Ctrl-C stops Claude Code
        (its whole process group) and is raised again; the next ask() continues the conversation.
        """
        self.start(rules)
        start, result = time.monotonic(), None
        try:
            try:
                self.proc.stdin.write(json.dumps({"type": "user", "message": {"role": "user", "content": task}}) + "\n")
                self.proc.stdin.flush()
            except BrokenPipeError:
                pass  # it ended just now: no result follows, so its last error is raised below
            for line in self.proc.stdout:
                try:
                    event = json.loads(line)
                except ValueError:
                    continue  # e.g. a line of ai-sandbox's own output
                if not isinstance(event, dict):  # e.g. a number on a line of its own
                    continue
                kind = event.get("type")
                if kind == "system" and event.get("session_id"):
                    self.session_id = event["session_id"]  # known before the answer: Ctrl-C keeps the conversation
                elif kind == "stream_event" and event.get("event", {}).get("type") == "content_block_delta":
                    delta = event["event"].get("delta") or {}
                    if delta.get("type") == "text_delta" and on_text:
                        on_text(delta.get("text", ""))
                    elif delta.get("type") == "thinking_delta" and on_thinking:
                        on_thinking(delta.get("thinking", ""))
                elif kind == "assistant" and on_step:
                    for block in event.get("message", {}).get("content", []):
                        if block.get("type") == "tool_use":
                            on_step(describe_tool(block.get("name", "tool"), block.get("input") or {}))
                elif kind == "result":
                    result = event
                    break
        except BaseException:  # Ctrl-C, or a failure here: the next ask() mustn't read this turn's rest as its answer
            self.close(stop=True)
            raise
        if result is None:
            self.errors.seek(0)
            problem = (self.errors.read().strip().splitlines() or [f"exit code {self.proc.wait()}"])[-1]
            self.close(stop=True)
            raise ClaudeCodeError(f"Claude Code stopped without an answer: {problem}")
        self.session_id = result.get("session_id") or self.session_id
        total = result.get("total_cost_usd") or 0.0
        cost, self.cost = max(0.0, total - self.cost), total
        return ClaudeResult(answer=(result.get("result") or "").strip(), session_id=self.session_id or "",
                            turns=result.get("num_turns", 0), seconds=time.monotonic() - start, cost_usd=cost,
                            error=bool(result.get("is_error")))

    def close(self, stop=False):
        """End the process: it finishes by itself once its input ends. stop: stop it now, with the commands it
        runs (its process group), e.g. on Ctrl-C."""
        proc, errors, self.proc, self.errors = self.proc, self.errors, None, None
        if proc:
            for f in (proc.stdin, proc.stdout):
                try:
                    f.close()
                except OSError:  # e.g. BrokenPipeError: it had ended
                    pass
            if stop and proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()
        if errors:
            errors.close()
