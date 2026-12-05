"""Voice for ollama-web: say a message instead of typing it, and hear the answers. Everything stays on this Mac.

- Recording: a small app of ollama-web's own reads the microphone (mic.swift, built once with swiftc into
  ~/.ollama_web/voice/). It is started with `open`, so macOS asks for the microphone for it: a program started
  in a terminal counts as the terminal app, and Emacs.app can't be given the microphone.
- Speech to text: Whisper large-v3-turbo (8-bit, 874 MB, downloaded once) through whisper.cpp (pywhispercpp), in
  a process of its own, so its memory is freed when it's done and a crash can't end the chat. A sentence takes
  about a second. It hears the language you speak (English, Chinese, ...).
- Answers aloud: macOS `say`, sentence by sentence while the answer is written, without code blocks and
  link addresses.

For tests: OLLAMA_WEB_MIC_FILE makes the app read that audio file instead of the microphone, and
OLLAMA_WEB_WHISPER_MODEL names the Whisper model file to use (e.g. the 78 MB tiny one).

    python voice.py transcribe MODEL RAW OUT   # what Voice.listen runs: 16 kHz 16-bit PCM in RAW, JSON to OUT
"""

import hashlib
import json
import math
import os
import plistlib
import re
import select
import shutil
import subprocess
import sys
import termios
import threading
import time
import tty
import urllib.request
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
MIC_SOURCE = HERE / "mic.swift"
APP_NAME = "ollama-web Mic.app"
MODEL_NAME = "ggml-large-v3-turbo-q8_0.bin"
MODEL_URL = f"https://huggingface.co/ggerganov/whisper.cpp/resolve/main/{MODEL_NAME}"
MODEL_SIZE = 874_188_075
MODEL_SHA256 = "317eb69c11673c9de1e1f0d459b253999804ec71ac4c23c17ecf5fbe24e259a1"
# Words Whisper would otherwise mishear ("Alima web" for ollama-web); it spells them like this when it hears them.
VOCABULARY = "ollama-web, Ollama, Qwen, MCP, Emacs, vterm, git, GitHub, README, Python, Claude Code."
SAMPLE_RATE = 16000
QUIET = 0.005  # loudest 50 ms of a recording below this RMS (about -46 dBFS): nothing was said
# The key that starts recording: F5 (the key with the microphone) or Option+V (Esc, v). Hold it while speaking, or
# tap it again when done; Enter also ends it. A terminal never hears a key let go, but a held key repeats, so the
# repeats stopping is the release.
VOICE_KEYS = (b"\x1b[15~", b"\x1bv")
ENTER = (b"\r", b"\n")
START_TIMEOUT = 15  # seconds for the app to start recording (macOS's question about the microphone excepted)
DIM, RESET = "\033[38;5;245m", "\033[0m"  # grey: Emacs vterm has no faint style
DENIED = ('macOS hasn\'t let "ollama-web Mic" use the microphone: turn it on in System Settings > Privacy & '
          'Security > Microphone, then try again')


class VoiceError(Exception):
    """Voice input can't work: the message says why and what to do."""


def note(text):
    print(f"{DIM}[{text}]{RESET}", flush=True)


def source_hash():
    return hashlib.sha256(MIC_SOURCE.read_bytes()).hexdigest()[:16]


class Voice:
    """Voice input for one chat: the microphone app and the Whisper model in folder (~/.ollama_web/voice)."""

    def __init__(self, folder):
        self.folder = Path(folder)
        self.app = self.folder / APP_NAME

    # --- Setup, once ----------------------------------------------------------------------------------

    def model(self):
        """The Whisper model file, downloaded first if needed (with its progress)."""
        if os.environ.get("OLLAMA_WEB_WHISPER_MODEL"):
            return Path(os.environ["OLLAMA_WEB_WHISPER_MODEL"])
        path = self.folder / MODEL_NAME
        if path.is_file() and path.stat().st_size == MODEL_SIZE:
            return path
        self._private()
        part = path.with_name(path.name + ".part")
        note(f"downloading the speech model once: {MODEL_SIZE / 1e6:.0f} MB, from Hugging Face; Ctrl-C stops")
        digest, done = hashlib.sha256(), 0
        try:
            request = urllib.request.Request(MODEL_URL, headers={"User-Agent": "ollama-web"})
            with urllib.request.urlopen(request, timeout=60) as response, open(part, "wb") as f:
                while chunk := response.read(1 << 20):
                    f.write(chunk)
                    digest.update(chunk)
                    done += len(chunk)
                    print(f"\r{DIM}  {done / MODEL_SIZE:.0%} of {MODEL_SIZE / 1e6:.0f} MB{RESET}\033[K", end="",
                          flush=True)
            if done != MODEL_SIZE or digest.hexdigest() != MODEL_SHA256:
                raise VoiceError(f"the speech model download was damaged ({done:,} bytes); try again")
            part.rename(path)
        except OSError as e:
            raise VoiceError(f"couldn't download the speech model: {e}") from None
        finally:
            print("\r\033[K", end="")
            part.unlink(missing_ok=True)
        return path

    def ensure_app(self):
        """Build the microphone app from mic.swift if it's missing or older than the source. A new build is a new
        app to macOS, so it asks for the microphone again; the build is kept until mic.swift changes."""
        stamp = source_hash()
        try:
            with open(self.app / "Contents" / "Info.plist", "rb") as f:
                if plistlib.load(f).get("OllamaWebSource") == stamp:
                    return
        except (OSError, plistlib.InvalidFileException):
            pass
        swiftc = shutil.which("swiftc")
        if not swiftc:
            raise VoiceError("building the microphone app needs Apple's command line tools: xcode-select --install")
        self._private()
        build = self.folder / f"build-{uuid.uuid4().hex[:8]}"
        app = build / APP_NAME
        (app / "Contents" / "MacOS").mkdir(parents=True)
        note("building the microphone app once (up to a minute)")
        try:
            run = lambda *cmd: subprocess.run(cmd, capture_output=True, text=True, timeout=600)
            res = run(swiftc, "-O", str(MIC_SOURCE), "-o", str(app / "Contents" / "MacOS" / "mic"))
            if res.returncode:
                raise VoiceError(f"couldn't build the microphone app: {(res.stderr or res.stdout).strip()[-500:]}")
            with open(app / "Contents" / "Info.plist", "wb") as f:
                plistlib.dump({
                    "CFBundleIdentifier": "local.ollama-web.mic", "CFBundleName": "ollama-web Mic",
                    "CFBundleExecutable": "mic", "CFBundlePackageType": "APPL", "CFBundleVersion": "1",
                    "LSUIElement": True,  # no Dock icon
                    "NSMicrophoneUsageDescription": "ollama-web turns what you say into text on this Mac. "
                                                    "The recording isn't sent anywhere, and is deleted at once.",
                    "OllamaWebSource": stamp,
                }, f)
            res = run("codesign", "--force", "--sign", "-", str(app))  # ad hoc: macOS remembers the permission
            if res.returncode:
                raise VoiceError(f"couldn't sign the microphone app: {res.stderr.strip()[-500:]}")
            shutil.rmtree(self.app, ignore_errors=True)
            app.rename(self.app)
        except (OSError, subprocess.SubprocessError) as e:
            raise VoiceError(f"couldn't build the microphone app: {e}") from None
        finally:
            shutil.rmtree(build, ignore_errors=True)

    def _private(self):
        self.folder.mkdir(mode=0o700, parents=True, exist_ok=True)

    # --- Listening ------------------------------------------------------------------------------------

    def listen(self, waiting):
        """Record while F5 (or Option+V) is held, or until it is tapped again or Enter is pressed, and return what
        was said as text, or "" (nothing heard, cancelled, or a problem, which it prints). waiting(label) is a
        context manager that shows a long wait."""
        if sys.platform != "darwin":
            note("voice input needs macOS")
            return ""
        if not sys.stdin.isatty():
            note("voice input needs the chat in a terminal")
            return ""
        rec = None
        try:
            model = self.model()
            self.ensure_app()
            self._clean()
            # This recording, named by this ollama-web's process ID; deleted once it's text.
            rec = self.folder / f"rec-{os.getpid()}-{uuid.uuid4().hex[:8]}"
            rec.mkdir(mode=0o700)
            seconds = self._record(rec)
            return self._transcribe(model, rec, seconds, waiting)
        except VoiceError as e:
            note(str(e))
            return ""
        except KeyboardInterrupt:
            print(f"\r\033[K{DIM}[cancelled]{RESET}")
            return ""
        finally:
            if rec:
                self._stop(rec)
                shutil.rmtree(rec, ignore_errors=True)
                (self.folder / "jobs" / f"{rec.name}.json").unlink(missing_ok=True)

    def _clean(self):
        """Delete the recordings and jobs of ollama-webs that ended while recording (e.g. killed)."""
        for path in [*self.folder.glob("rec-*"), *(self.folder / "jobs").glob("rec-*")]:
            pid = path.name.split("-")[1]
            if pid.isdigit() and not running(int(pid)):
                shutil.rmtree(path, ignore_errors=True) if path.is_dir() else path.unlink(missing_ok=True)

    def _record(self, rec):
        """Start the app on rec and show it recording until Enter. Returns the seconds recorded."""
        jobs = self.folder / "jobs"
        jobs.mkdir(mode=0o700, exist_ok=True)
        job = {"dir": str(rec), "pid": os.getpid()}
        if os.environ.get("OLLAMA_WEB_MIC_FILE"):
            job["file"] = os.environ["OLLAMA_WEB_MIC_FILE"]
        (jobs / f"{rec.name}.tmp").write_text(json.dumps(job))
        (jobs / f"{rec.name}.tmp").rename(jobs / f"{rec.name}.json")  # whole, before the app looks
        res = subprocess.run(["open", "-n", "-g", "-a", str(self.app)], capture_output=True, text=True, timeout=30)
        if res.returncode:
            raise VoiceError(f"couldn't start the microphone app: {res.stderr.strip()}")
        fd = sys.stdin.fileno()
        saved = termios.tcgetattr(fd)
        tty.setcbreak(fd)  # keys arrive one by one and aren't shown; Ctrl-C still interrupts
        try:
            return self._watch(rec, fd)
        finally:
            termios.tcsetattr(fd, termios.TCSAFLUSH, saved)

    def _watch(self, rec, fd):
        started, asked, keys, seconds = time.monotonic(), False, b"", 0.0
        last_key, released_after = None, release_time()  # the voice key, last seen while recording
        while True:
            state = self._status(rec)
            if state == "asking" and not asked:
                note('macOS asks whether "ollama-web Mic" may use the microphone: click Allow')
                asked = True
            elif state == "denied":
                raise VoiceError(DENIED)
            elif state.startswith("error"):
                raise VoiceError(f"the microphone app: {state.removeprefix('error').strip()}")
            elif state == "done":  # it stopped by itself (the 10-minute limit)
                print("\r\033[K", end="")
                return seconds
            elif state.startswith("recording"):
                _, s, level = state.split()
                seconds = float(s)
                print(f"\r{DIM}● listening {seconds:4.0f}s {meter(float(level))}  done: let go of F5 (or tap it, or "
                      f"Enter); Ctrl-C: cancel{RESET}\033[K", end="", flush=True)
            elif not state and time.monotonic() - started > START_TIMEOUT:
                raise VoiceError("the microphone app didn't start")
            if last_key and time.monotonic() - last_key > released_after:
                break  # let go (its repeats stopped), or tapped again
            if select.select([fd], [], [], 0.1)[0]:
                keys += os.read(fd, 64)
                if not state.startswith("recording"):
                    keys = b""  # keys pressed before it records don't end it
                    continue
                for key in VOICE_KEYS:
                    if key in keys:
                        last_key, keys = time.monotonic(), keys.replace(key, b"")
                if any(key in keys for key in ENTER):
                    break
                keys = keys[-8:]  # a key's escape sequence may come in two reads
        self._stop(rec)
        print("\r\033[K", end="")
        return seconds

    def _stop(self, rec):
        """Have the app stop recording, and wait (up to 5 s) until it has written all of it."""
        if not rec.is_dir() or not (rec / "job.json").exists():
            return  # the app never took the job
        (rec / "stop").touch()
        deadline = time.monotonic() + 5
        while not re.match(r"done|denied|error", self._status(rec)) and time.monotonic() < deadline:
            time.sleep(0.05)

    @staticmethod
    def _status(rec):
        try:
            return (rec / "status").read_text().strip()
        except OSError:
            return ""

    def _transcribe(self, model, rec, seconds, waiting):
        raw = rec / "voice.raw"
        if not raw.exists() or raw.stat().st_size < SAMPLE_RATE * 2 * 0.3:
            note("heard nothing: the recording was too short")
            return ""
        out = rec / "text.json"
        cmd = [sys.executable, "-I", str(Path(__file__).resolve()), "transcribe", str(model), str(raw), str(out)]
        with waiting(f"turning {seconds:.0f}s of speech into text"):
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        try:
            result = json.loads(out.read_text())
        except (OSError, ValueError):
            lines = [l for l in (res.stderr or "").splitlines() if l.strip() and not l.startswith(("whisper_", "ggml_"))]
            raise VoiceError(f"speech to text failed (exit {res.returncode}): {' '.join(lines[-3:])[-400:]}") from None
        if result.get("quiet"):
            note("heard nothing: is the right microphone picked in System Settings > Sound > Input?")
            return ""
        text = result.get("text", "").strip()
        if not text:
            note("heard no words")
        return text


def release_time():
    """Seconds without a repeat of the held voice key that mean it was let go: 3 of macOS's repeat intervals
    (KeyRepeat, in 15 ms steps; 6, 90 ms, when it isn't set), and at least half a second, as Emacs can be slow to
    pass a key on."""
    try:
        steps = int(subprocess.run(["defaults", "read", "-g", "KeyRepeat"], capture_output=True, text=True,
                                   timeout=5).stdout)
    except (OSError, ValueError, subprocess.SubprocessError):
        steps = 6
    return max(0.5, 3 * steps * 0.015)


def running(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:  # someone else's process
        return True
    return True


def meter(level):
    """A loudness bar for an RMS level: -60 dBFS (silence) to -10 (loud) in 10 steps."""
    db = 20 * math.log10(max(level, 1e-6))
    n = max(0, min(10, round((db + 60) / 5)))
    return "▮" * n + "▯" * (10 - n)


def transcribe_main(model, raw, out):
    """Turn 16 kHz 16-bit PCM in raw into text with Whisper; writes {"text": ..., "quiet": ...} to out."""
    import numpy as np
    from pywhispercpp.model import Model

    audio = np.fromfile(raw, dtype="<i2").astype(np.float32) / 32768
    window = SAMPLE_RATE // 20
    loudest = max((float(np.sqrt(np.mean(audio[i:i + window] ** 2))) for i in range(0, len(audio), window)),
                  default=0.0)
    if loudest < QUIET:  # Whisper "hears" words in silence (e.g. "Thank you."), so it isn't asked
        Path(out).write_text(json.dumps({"text": "", "quiet": True}))
        return
    whisper = Model(str(model), print_progress=False, print_realtime=False, redirect_whispercpp_logs_to=None)
    segments = whisper.transcribe(audio, language="", initial_prompt=VOCABULARY)  # "": the language it hears
    text = " ".join(s.text.strip() for s in segments).strip()
    Path(out).write_text(json.dumps({"text": text, "quiet": False}, ensure_ascii=False))


# --- Answers aloud ------------------------------------------------------------------------------------

FENCE_LINE = re.compile(r" {0,3}(`{3,}|~{3,})")
TABLE_RULE = re.compile(r"\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)*\|?")
SENTENCE_END = re.compile(r"[.!?](?=\s)|[。！？]")
CJK = re.compile(r"[㐀-鿿豈-﫿]")


def speech_line(line):
    """A line of an answer as it should sound: no Markdown marks or link addresses; a table row as a list."""
    s = line.strip()
    if not s or TABLE_RULE.fullmatch(s):
        return ""
    if s.startswith("|"):
        s = ", ".join(cell.strip() for cell in s.strip("|").split("|") if cell.strip())
    s = re.sub(r"^(#{1,6}|[-*+]|\d+[.)]|>)\s+", "", s)
    s = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", s)  # a link or picture: its text
    s = re.sub(r"<?https?://[^\s>)]+>?", "", s)  # a bare address
    s = re.sub(r"(?<!\w)(\*\*|__|\*|_)(?=\S)(.+?)(?<=\S)\1(?!\w)", r"\2", s)
    s = re.sub(r"\s+", " ", s.replace("`", "")).strip()
    if s and s[-1].isascii() and s[-1].isalnum():
        s += "."  # a pause after a heading or list item, as when reading
    return s


class SpeechText:
    """An answer, as it streams in, turned into pieces to read aloud (speech_line): each line once it's whole, and
    each sentence of a line still being written, so reading starts long before the answer ends. Code blocks are
    left out; a table row or a fence is only taken whole."""

    def __init__(self):
        self.pending, self.fence = "", None

    def feed(self, text):
        """The pieces that text completes."""
        self.pending += text
        pieces = []
        while "\n" in self.pending:
            line, self.pending = self.pending.split("\n", 1)
            pieces.append(self._line(line))
        if not self.fence and self.pending.strip()[:1] not in ("", "|", "`", "~"):
            ends = [m.end() for m in SENTENCE_END.finditer(self.pending)
                    if not re.fullmatch(r"\s*\d+[.)]", self.pending[:m.end()])]  # "2. " starts a list item
            if ends:
                pieces.append(self._line(self.pending[:ends[-1]]))
                self.pending = self.pending[ends[-1]:]
        return [p for p in pieces if p]

    def finish(self):
        """The piece left at the end of the answer."""
        line, self.pending = self.pending, ""
        return [p for p in [self._line(line)] if p]

    def _line(self, line):
        fence = FENCE_LINE.match(line)
        if self.fence:  # inside a code block until its closing fence
            if fence and fence[1][0] == self.fence[0] and len(fence[1]) >= len(self.fence) \
                    and not line[fence.end():].strip():
                self.fence = None
            return ""
        if fence:
            self.fence = fence[1]
            return ""
        return speech_line(line)


def speech_text(markdown):
    """A whole answer as it should sound (SpeechText), a piece per line."""
    reader = SpeechText()
    return "\n".join(reader.feed(markdown) + reader.finish())


# Apple's novelty voices (Eloquence): `say -v '?'` lists them first, but their Chinese sounds foreign and robotic.
NOVELTY_VOICES = {"Eddy", "Flo", "Grandma", "Grandpa", "Reed", "Rocko", "Sandy", "Shelley"}
# Words a minute for Chinese: 1.5 times Tingting's own speed (a sentence of 7.4 s takes 4.9 s).
CHINESE_RATE = 280


def chinese_voice(voices):
    """The best Chinese voice in `say -v '?'` output, or None: a native one (Tingting, ...) before a novelty one,
    mainland before Taiwan before Hong Kong (Cantonese), and a downloaded Premium or Enhanced one first."""
    ranked = []
    for line in voices.splitlines():
        m = re.match(r"(.+?)\s+(zh_CN|zh_TW|zh_HK)\s+#", line)
        if m:
            name = m[1].strip()
            quality = 2 if name.endswith("(Premium)") else 1 if name.endswith("(Enhanced)") else 0
            ranked.append((name.split(" (")[0] in NOVELTY_VOICES, ["zh_CN", "zh_TW", "zh_HK"].index(m[2]),
                           -quality, len(ranked), name))
    return min(ranked)[-1] if ranked else None


def is_chinese(text):
    cjk = len(CJK.findall(text))
    return cjk > 0 and cjk >= 0.3 * sum(c.isalpha() for c in text)


class Speaker:
    """Reads answers aloud with `say` while they are written: begin() before an answer, feed() what streams in,
    end() after it; stop() ends it any time. Pieces wait in a queue (the model writes faster than anyone speaks)
    and a thread reads them in turn, those in the same voice (a Chinese one for Chinese) with one `say`.
    mode: which answers, "voice" (those to what was said, the default), "on" (every one) or "off"."""

    def __init__(self):
        self.mode = "voice"
        self._text = None  # the SpeechText of the answer being written, between begin() and end()
        self._queue = []
        self._proc = None
        self._wake = threading.Condition()
        self._worker = None
        self._voices = None

    def begin(self):
        """Read the answer that is about to be written (what was being read stops)."""
        self.stop()
        self._text = SpeechText()

    def feed(self, text):
        """Text of the answer, as it streams in; nothing happens outside begin() and end()."""
        reader = self._text
        if reader:
            self._add(reader.feed(text))

    def end(self):
        """The answer is written: read what's left of it."""
        reader, self._text = self._text, None
        if reader:
            self._add(reader.finish())

    def stop(self):
        """Stop reading aloud, and forget what was waiting. Returns whether anything was being read."""
        with self._wake:
            proc, self._proc = self._proc, None
            busy = bool(self._queue) or bool(proc and proc.poll() is None)
            self._queue, self._text = [], None
        if proc and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.kill()
        return busy

    def _add(self, pieces):
        if not pieces:
            return
        with self._wake:
            self._queue += pieces
            if not self._worker:
                self._worker = threading.Thread(target=self._read, daemon=True)
                self._worker.start()
            self._wake.notify()

    def _read(self):
        while True:
            with self._wake:
                while not self._queue:
                    self._wake.wait()
                chinese = is_chinese(self._queue[0])
                n = next((i for i, p in enumerate(self._queue) if is_chinese(p) != chinese), len(self._queue))
                pieces, self._queue = self._queue[:n], self._queue[n:]
                try:
                    # Its own session: Ctrl-C at the prompt reaches ollama-web, which stops it and says so.
                    self._proc = proc = subprocess.Popen(self._command(chinese), stdin=subprocess.PIPE,
                                                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                                         start_new_session=True)
                except OSError as e:
                    note(f"couldn't read it aloud: {e} (`say` is macOS only)")
                    self._queue = []
                    continue
            try:
                proc.communicate("\n".join(pieces).encode("utf-8"))  # until it has said them
            except (OSError, ValueError):
                pass
            with self._wake:
                if self._proc is proc:
                    self._proc = None

    def _command(self, chinese):
        if not chinese:
            return ["say"]
        if self._voices is None:
            try:
                self._voices = subprocess.run(["say", "-v", "?"], capture_output=True, text=True, timeout=10).stdout
            except (OSError, subprocess.SubprocessError):
                self._voices = ""
        voice = chinese_voice(self._voices)
        return ["say", "-r", str(CHINESE_RATE)] + (["-v", voice] if voice else [])


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "transcribe":
        transcribe_main(*sys.argv[2:])
    elif len(sys.argv) in (2, 3) and sys.argv[1] == "setup":  # install.sh: ready before the first F5
        data = Path("~/.ollama_web").expanduser()
        data.mkdir(mode=0o700, exist_ok=True)  # owner-only, as ollama-web makes it
        try:
            voice = Voice(Path(sys.argv[2]) if len(sys.argv) == 3 else data / "voice")
            voice.model()
            voice.ensure_app()
        except VoiceError as e:
            sys.exit(f"Voice: {e}")
        print("Voice: ready (hold F5 in the chat while you speak)")
    else:
        sys.exit(__doc__)
