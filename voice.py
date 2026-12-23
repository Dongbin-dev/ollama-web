"""Voice for ollama-web: say a message instead of typing it, and hear the answers. Everything stays on this Mac.

- Recording: a small app of ollama-web's own reads the microphone (mic.swift, built once with swiftc into
  ~/.ollama_web/voice/). It is started with `open`, so macOS asks for the microphone for it: a program started
  in a terminal counts as the terminal app, and Emacs.app can't be given the microphone.
- Speech to text: Whisper large-v3-turbo (8-bit, 874 MB, downloaded once) through whisper.cpp (pywhispercpp), in
  a process of its own, so its memory is freed when it's done and a crash can't end the chat. A sentence takes
  about a second. It hears the language you speak (English, Chinese, ...).
- Answers aloud: sentence by sentence while the answer is written, without code blocks and link addresses, in a
  Kokoro or Piper voice (/speak NAME; made on this Mac by a helper with a Python 3.12 of its own, set up once in
  ~/.ollama_web/voice/tts, ~2 GB), or macOS `say`'s ("mac", and until the voices are set up).

For tests: OLLAMA_WEB_MIC_FILE makes the app read that audio file instead of the microphone, and
OLLAMA_WEB_WHISPER_MODEL names the Whisper model file to use (e.g. the 78 MB tiny one).

    python voice.py transcribe MODEL RAW OUT   # what Voice.listen runs: 16 kHz 16-bit PCM in RAW, JSON to OUT
    python voice.py tts-serve FILES            # what TTS runs (its own Python): speech in /speak's voices
"""

import fcntl
import hashlib
import http.client
import json
import math
import os
import plistlib
import re
import select
import shutil
import subprocess
import sys
import tempfile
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
VOCABULARY = "ollama-web, Ollama, Qwen, Glimmer, MCP, Emacs, vterm, git, GitHub, README, Python, Claude Code."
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
# The voices /speak can choose besides macOS's own ("mac"): the user's picks from samples of all of Kokoro's and
# some of Piper's (2026-12-11). Name: (language, its file in the helper's files). A Kokoro voice is used with the
# model in its folder; Kokoro's names say the voice: a/b American/British English, z Mandarin, f/m woman/man.
VOICES = {"af_heart": ("en", "Kokoro-82M/voices/af_heart.pt"),
          "af_maple": ("en", "Kokoro-82M-v1.1-zh/voices/af_maple.pt"),
          "hfc_female": ("en", "piper/en_US-hfc_female-medium.onnx"),
          **{name: ("zh", f"Kokoro-82M-v1.1-zh/voices/{name}.pt")
             for name in ("zf_021", "zf_076", "zf_077", "zf_083", "zf_088")}}
MAC = "mac"
DEFAULT_VOICES = {"en": "af_heart", "zh": "zf_021"}
# Their files, pinned: where in the helper's files, (Hugging Face repository, revision, path there, bytes, SHA-256).
KOKORO = ("hexgrad/Kokoro-82M", "f3ff3571791e39611d31c381e3a41a3af07b4987")
KOKORO_ZH = ("hexgrad/Kokoro-82M-v1.1-zh", "01e7505bd6a7a2ac4975463114c3a7650a9f7218")
PIPER = ("rhasspy/piper-voices", "787e2bde51f316fdd6727dbe37b765f37c766413")
PIPER_HFC = "en/en_US/hfc_female/medium/en_US-hfc_female-medium.onnx"
TTS_FILES = {
    "Kokoro-82M/config.json":
        (*KOKORO, "config.json", 2351, "5abb01e2403b072bf03d04fde160443e209d7a0dad49a423be15196b9b43c17f"),
    "Kokoro-82M/kokoro-v1_0.pth":
        (*KOKORO, "kokoro-v1_0.pth", 327212226, "496dba118d1a58f5f3db2efc88dbdc216e0483fc89fe6e47ee1f2c53f18ad1e4"),
    "Kokoro-82M/voices/af_heart.pt":
        (*KOKORO, "voices/af_heart.pt", 523425, "0ab5709b8ffab19bfd849cd11d98f75b60af7733253ad0d67b12382a102cb4ff"),
    "Kokoro-82M-v1.1-zh/config.json":
        (*KOKORO_ZH, "config.json", 3228, "bc333efa5ce4ceff433c8c8e5d027a1eca0166001e4e4a62bea2d26ff7a46890"),
    "Kokoro-82M-v1.1-zh/kokoro-v1_1-zh.pth":
        (*KOKORO_ZH, "kokoro-v1_1-zh.pth", 327247856,
         "b1d8410fa44dfb5c15471fd6c4225ea6b4e9ac7fa03c98e8bea47a9928476e2b"),
    **{f"Kokoro-82M-v1.1-zh/voices/{name}.pt": (*KOKORO_ZH, f"voices/{name}.pt", size, sha256) for name, size, sha256 in (
        ("af_maple", 523425, "f1211a6b94795d843cb7957568ccf2208e6ce76d2fbb36c7279b24e1be9b862f"),
        ("zf_021", 523331, "165d873e726d09cefa4340024a539811a6bb7c971f83bf2aae0ef4f95e97c292"),
        ("zf_076", 523331, "f2d4ca998662851856819fffdfeb51ca0e4450979b4385564538ae16f60fc7d6"),
        ("zf_077", 523331, "11913b6362ebfcfc1ef4abc5225a4910dbe1514dbaf6c590c17565c673692936"),
        ("zf_083", 523331, "a6704e1d8a635413db4b8930b850f00a32a9634ec04c365b818f08f4af9d81a2"),
        ("zf_088", 523331, "beb8f5ccf5d8b3ac81054607f70ff0e7427ba33f4e46a15a83fa212daa23f75b"))},
    "piper/en_US-hfc_female-medium.onnx":
        (*PIPER, PIPER_HFC, 63221984, "5b3d6e36a33a1eb0e50b54900c229127e3059400885eb5e8f128ff04b31cd73c"),
    "piper/en_US-hfc_female-medium.onnx.json":
        (*PIPER, PIPER_HFC + ".json", 6385, "8c7ed7408e7a37602ad6aff4785f44ecb69616b0153ec6a23e920713eba51fac"),
}
TTS_REQUIREMENTS = HERE / "requirements-voice.txt"  # the helper's packages, every one pinned
TTS_PYTHON = "3.12.16"  # Kokoro and misaki (its text to sounds) need < 3.13; the samples were made with this
TTS_IDLE = 600  # seconds with nothing to say after which the helper ends, freeing its memory (1.5-2.6 GB)
TTS_TIMEOUT = 120  # seconds for a piece: the first loads Python, PyTorch and the model (~10 s)


class VoiceError(Exception):
    """Voice input can't work: the message says why and what to do."""


def note(text):
    print(f"{DIM}[{text}]{RESET}", flush=True)


def fetch(url, path, size, sha256, what):
    """Download url to path (with its progress), checked against its size and SHA-256. Raises VoiceError."""
    part = path.with_name(path.name + ".part")
    digest, done = hashlib.sha256(), 0
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "ollama-web"})
        with urllib.request.urlopen(request, timeout=60) as response, open(part, "wb") as f:
            while chunk := response.read(1 << 20):
                f.write(chunk)
                digest.update(chunk)
                done += len(chunk)
                print(f"\r{DIM}  {done / size:.0%} of {size / 1e6:.0f} MB{RESET}\033[K", end="", flush=True)
        if done != size or digest.hexdigest() != sha256:
            raise VoiceError(f"the {what} download was damaged ({done:,} bytes); try again")
        part.rename(path)
    except (OSError, http.client.HTTPException) as e:
        raise VoiceError(f"couldn't download the {what}: {e}") from None
    finally:
        print("\r\033[K", end="")
        part.unlink(missing_ok=True)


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
        note(f"downloading the speech model once: {MODEL_SIZE / 1e6:.0f} MB, from Hugging Face; Ctrl-C stops")
        fetch(MODEL_URL, path, MODEL_SIZE, MODEL_SHA256, "speech model")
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
                data = os.read(fd, 64)
                if not data:
                    break
                keys += data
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


def by_language(piece):
    """A piece split where it goes from English to Chinese or back, at the end of a sentence: each part is then
    said in its language's voice (an English one can't say Chinese)."""
    ends = [0] + [m.end() for m in SENTENCE_END.finditer(piece)] + [len(piece)]
    parts = []
    for sentence in (piece[a:b].strip() for a, b in zip(ends, ends[1:])):
        if not sentence:
            continue
        if parts and is_chinese(parts[-1]) == is_chinese(sentence):
            parts[-1] += ("" if is_chinese(sentence) else " ") + sentence
        else:
            parts.append(sentence)
    return parts


class TTS:
    """The helper that makes speech in /speak's voices (tts_serve), and its setup in folder (~/.ollama_web/voice/tts,
    ~2 GB): a Python 3.12 with the packages of requirements-voice.txt, put there by uv (from ollama-web's own
    environment), and the voices' files. It runs while answers are read aloud, in a session of its own (Ctrl-C at the
    prompt is ollama-web's), and ends when it has had nothing to say for TTS_IDLE seconds, or when ollama-web does."""

    def __init__(self, folder):
        self.folder = folder
        self.python = folder / "venv" / "bin" / "python"
        self.files = folder / "files"
        self.stamp = hashlib.sha256((TTS_REQUIREMENTS.read_text() + TTS_PYTHON + json.dumps(TTS_FILES, sort_keys=True))
                                    .encode()).hexdigest()[:16]  # what a setup puts there: another means set up again
        self._proc = None
        self._lock = threading.Lock()  # one piece at a time

    def ready(self):
        """Whether it's set up: the setup got to its end, for these packages and files."""
        try:
            return (self.folder / "ready").read_text().strip() == self.stamp
        except OSError:
            return False

    def setup(self):
        """Set it all up, with its progress (a few minutes, the first time); what's there already is kept. Ctrl-C
        stops; a setup run again goes on from there. Raises VoiceError."""
        self.folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        with open(self.folder / "setup.lock", "w") as lock:  # one setup at a time: another chat may start one too
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not self.ready():  # the other chat's setup may have just done it
                self._setup()

    def _setup(self):
        note("setting up the voices once: ~2 GB, from PyPI, GitHub and Hugging Face; Ctrl-C stops")
        uv = shutil.which("uv", path=str(Path(sys.executable).parent))
        if not uv:  # ollama-web installed before the voices came: uv comes in as requirements.txt says
            pin = next((l.strip() for l in (HERE / "requirements.txt").read_text().splitlines()
                        if l.startswith("uv==")), "uv")
            self._run([sys.executable, "-m", "pip", "install", "-q", pin], "installing uv")
            uv = shutil.which("uv", path=str(Path(sys.executable).parent))
            if not uv:
                raise VoiceError(f"setting up the voices needs uv, which pip didn't put next to {sys.executable}")
        cache = self.folder / "cache"
        env = {**os.environ, "UV_PYTHON_INSTALL_DIR": str(self.folder / "python"), "UV_CACHE_DIR": str(cache),
               "UV_PYTHON_PREFERENCE": "only-managed", "UV_NO_CONFIG": "1"}
        note(f"  Python {TTS_PYTHON}")
        self._run([uv, "python", "install", "-q", TTS_PYTHON], "installing Python", env)
        self._run([uv, "venv", "-q", "--allow-existing", "--python", TTS_PYTHON, str(self.folder / "venv")],
                  "making its environment", env)
        note("  its packages (Kokoro, Piper, PyTorch: ~1.2 GB)")
        self._run([uv, "pip", "sync", "-q", "--python", str(self.python), str(TTS_REQUIREMENTS)],
                  "installing its packages", env)
        shutil.rmtree(cache, ignore_errors=True)  # the downloads uv kept (~1 GB): installed now
        for name, (repo, revision, path, size, sha256) in TTS_FILES.items():
            target = self.files / name
            if target.is_file() and target.stat().st_size == size and file_sha256(target) == sha256:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            if size > 10_000_000:
                note(f"  {name.split('/')[-1]}")
            fetch(f"https://huggingface.co/{repo}/resolve/{revision}/{path}", target, size, sha256, name)
        note("  trying each voice")
        try:
            for name, (lang, _) in VOICES.items():
                with tempfile.TemporaryDirectory() as tmp:
                    if not self.make(name, "好了。" if lang == "zh" else "Ready.", Path(tmp) / "try.wav"):
                        raise VoiceError(f"setting up the voices failed: {name} said nothing")
        finally:
            self.close()
        (self.folder / "ready").write_text(self.stamp + "\n")

    def _run(self, cmd, what, env=None):
        res = subprocess.run(cmd, capture_output=True, text=True, env=env)
        if res.returncode:
            last = (res.stderr or res.stdout).strip().splitlines()[-3:]
            raise VoiceError(f"setting up the voices failed {what}: {' '.join(last) or res.returncode}")

    def make(self, voice, text, out):
        """Make text, said in voice, into the WAV file out. Returns whether there was anything to say (only marks is
        nothing). Raises VoiceError if the helper fails; the next piece starts it again."""
        with self._lock:
            for attempt in (1, 2):  # again once: it may have just ended for being idle
                proc = self._proc
                if not proc or proc.poll() is not None:
                    proc = self._proc = self._start()
                try:
                    proc.stdin.write(json.dumps({"voice": voice, "text": text, "out": str(out)}) + "\n")
                    proc.stdin.flush()
                    late = not select.select([proc.stdout], [], [], TTS_TIMEOUT)[0]
                    line = "" if late else proc.stdout.readline()
                except (OSError, ValueError):  # it had ended
                    late, line = False, ""
                if line:
                    break
                self._proc = None
                self._stop(proc, wait=0 if late else 5)
                if attempt == 2 or proc.returncode != 0:  # 0: it ended for being idle
                    raise VoiceError(f"the voice helper {'took too long' if late else 'ended'}{self._last_log()}")
        try:
            reply = json.loads(line)
        except ValueError:
            raise VoiceError(f"the voice helper answered {line[:100]!r}") from None
        if "error" in reply:
            raise VoiceError(reply["error"])
        return reply["made"]

    def _start(self):
        log = open(self.folder / "tts.log", "w")  # what it says, for when it fails
        try:
            return subprocess.Popen([str(self.python), "-I", str(HERE / "voice.py"), "tts-serve", str(self.files)],
                                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True,
                                    cwd=self.folder, start_new_session=True,
                                    env={**os.environ, "HF_HUB_OFFLINE": "1", "HF_HOME": str(self.folder / "hf")})
        except OSError as e:
            raise VoiceError(f"couldn't start the voice helper: {e}") from None
        finally:
            log.close()

    def _last_log(self):
        try:
            lines = [l for l in (self.folder / "tts.log").read_text(errors="replace").splitlines() if l.strip()]
        except OSError:
            return ""
        return f": {lines[-1][-300:]}" if lines else ""

    @staticmethod
    def _stop(proc, wait=0):
        if wait and proc.poll() is None:
            try:
                proc.wait(timeout=wait)
            except subprocess.TimeoutExpired:
                pass
        if proc.poll() is None:
            proc.kill()
        proc.wait()
        for f in (proc.stdin, proc.stdout):
            try:
                f.close()
            except OSError:
                pass

    def close(self):
        """End the helper now (it frees its memory)."""
        with self._lock:
            proc, self._proc = self._proc, None
            if proc:
                try:
                    proc.stdin.close()  # its end of input: it ends by itself
                except OSError:
                    pass
                self._stop(proc, wait=5)


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def zh_speed(len_ps):
    """Kokoro's Chinese speed for a piece of len_ps sounds, as its maker's samples (make_zh.py, the samples the voices
    were chosen by): a long one is said slower, as the model rushes those otherwise."""
    speed = 1 if len_ps <= 83 else 0.8 if len_ps >= 183 else 1 - (len_ps - 83) / 500
    return speed * 1.1


def tts_serve(files):
    """The helper, run by TTS in its own Python: a request a line in (JSON: voice, text, out), a line out for each
    ({"made": whether there was anything to say} or {"error": why}). The models are loaded the first time a voice
    needs them. It ends at the end of its input, or after TTS_IDLE seconds without a request."""
    files = Path(files)
    replies = os.fdopen(os.dup(1), "w")
    os.dup2(2, 1)  # what the libraries print goes to the log, not into the replies
    import wave
    import numpy as np
    import soundfile as sf
    from kokoro import KModel, KPipeline
    from piper_tts import PiperVoice

    models, pipelines, pipers = {}, {}, {}

    def kokoro(name, text, out):
        folder = VOICES[name][1].split("/")[0]
        repo = next(r for r, _ in (KOKORO, KOKORO_ZH) if r.endswith("/" + folder))
        code = "z" if VOICES[name][0] == "zh" else name[0]
        if (folder, code) not in pipelines:
            if folder not in models:
                base = files / folder
                models[folder] = KModel(repo_id=repo, config=str(base / "config.json"),
                                        model=str(next(base.glob("*.pth")))).eval()
            english = None
            if code == "z":  # English words in Chinese: their sounds as the English pipeline has them
                g2p = KPipeline(lang_code="a", repo_id=repo, model=False)
                english = lambda words: next((r.phonemes for r in g2p(words)), "")
            pipelines[folder, code] = KPipeline(lang_code=code, repo_id=repo, model=models[folder],
                                                en_callable=english)
        audio = [r.audio.numpy() for r in pipelines[folder, code](
            text, voice=str(files / VOICES[name][1]), speed=zh_speed if code == "z" else 1) if r.audio is not None]
        if audio:
            sf.write(out, np.concatenate(audio), 24000)
        return bool(audio)

    def piper(name, text, out):
        if name not in pipers:
            pipers[name] = PiperVoice.load(str(files / VOICES[name][1]))
        with wave.open(out, "wb") as w:
            pipers[name].synthesize_wav(text, w)  # as the samples were made
            return w.getnframes() > 0

    while select.select([sys.stdin], [], [], TTS_IDLE)[0]:
        line = sys.stdin.readline()
        if not line:
            break
        try:
            request = json.loads(line)
            name = request["voice"]
            make = piper if VOICES[name][1].startswith("piper/") else kokoro
            reply = {"made": make(name, request["text"], request["out"])}
        except Exception as e:  # this piece; the next may work
            reply = {"error": f"{type(e).__name__}: {e}"}
        replies.write(json.dumps(reply) + "\n")
        replies.flush()


class Speaker:
    """Reads answers aloud while they are written: begin() before an answer, feed() what streams in, end() after it;
    stop() ends it any time. Pieces wait in a queue (the model writes faster than anyone speaks) and a thread reads
    them in turn: in a voice of /speak's (voices, English and Chinese), a piece at a time, made by the helper (tts)
    and played while the next is made; in macOS's ("mac"), those in the same voice with one `say`. A voice that
    isn't set up, or a piece the helper fails, is read by macOS instead.
    mode: which answers, "voice" (those to what was said, the default), "on" (every one) or "off"."""

    def __init__(self, tts=None, voices=None):
        self.mode = "voice"
        self.tts = tts
        self.voices = {**DEFAULT_VOICES, **{lang: name for lang, name in (voices or {}).items()
                                            if name == MAC or VOICES.get(name, ("",))[0] == lang}}
        self._text = None  # the SpeechText of the answer being written, between begin() and end()
        self._queue = []
        self._proc = None  # what's saying a piece: say, or afplay with its sound file
        self._sound = None
        self._answer = 0  # counts begin()s and stop()s: a piece made for an earlier one isn't played
        self._mac_for = None  # the answer that macOS reads the rest of, after the helper failed
        self._making = False
        self._wake = threading.Condition()
        self._worker = None
        self._voices = None
        self._noted = False

    def unready(self):
        """The chosen voices that aren't set up."""
        return [] if self.tts and self.tts.ready() else sorted({n for n in self.voices.values() if n != MAC})

    def begin(self):
        """Read the answer that is about to be written (what was being read stops)."""
        self.stop()
        if not self._noted and self.unready():
            self._noted = True
            names = " and ".join(self.unready())
            note(f"{names} {'is' if ' ' not in names else 'are'}n't set up yet, so macOS reads aloud: "
                 f"/speak {self.unready()[0]} sets {'it' if ' ' not in names else 'them'} up (~2 GB, once)")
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
            self._answer += 1
            proc, self._proc = self._proc, None
            busy = bool(self._queue) or self._making or bool(proc and proc.poll() is None)
            self._queue, self._text = [], None
        if proc and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.kill()
        return busy

    def _add(self, pieces):
        pieces = [part for piece in pieces for part in by_language(piece)]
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
            try:
                self._read_one()
            except Exception as e:  # this piece; reading aloud goes on
                self._making = False
                note(f"couldn't read it aloud: {e}")

    def _read_one(self):
        """Say the next piece (or the next pieces, with say), once there is one."""
        with self._wake:
            while not self._queue:
                self._wake.wait()
            answer = self._answer
            chinese = is_chinese(self._queue[0])
            name = self.voices["zh" if chinese else "en"]
            if name != MAC and self._mac_for != answer and not self.unready():
                piece, self._queue = self._queue[0], self._queue[1:]
                self._making = True
            else:
                name = MAC
                n = next((i for i, p in enumerate(self._queue) if is_chinese(p) != chinese), len(self._queue))
                pieces, self._queue = self._queue[:n], self._queue[n:]
        if name == MAC:
            self._say(pieces, chinese, answer)
        else:
            self._made(name, piece, answer)

    def _made(self, name, piece, answer):
        """Make piece in voice name (while the last one plays), then play it once that one has ended."""
        fd, sound = tempfile.mkstemp(prefix="ollama-web-", suffix=".wav")
        os.close(fd)  # the helper writes it
        sound = Path(sound)
        try:
            made = self.tts.make(name, piece, sound)
        except VoiceError as e:
            made = None
            with self._wake:
                current = self._answer == answer
                if current:  # the rest of this answer: macOS's (the next tries the voice again)
                    self._mac_for = answer
                    self._queue.insert(0, piece)
            if current:
                note(f"couldn't read it in {name} ({e}); macOS reads the rest of this answer")
        finally:
            self._making = False
        if not made:
            sound.unlink(missing_ok=True)
            return
        self._wait()
        self._play(["afplay", str(sound)], None, answer, sound)

    def _say(self, pieces, chinese, answer):
        self._wait()
        self._play(self._command(chinese), "\n".join(pieces), answer)

    def _wait(self):
        """Until what is saying the last piece has ended."""
        proc = self._proc
        if proc:
            proc.wait()

    def _play(self, cmd, text, answer, sound=None):
        """Say a piece (text to cmd's input, or cmd plays sound); say waits until it has said it, afplay doesn't."""
        with self._wake:
            if self._answer != answer:  # stopped meanwhile
                if sound:
                    sound.unlink(missing_ok=True)
                return
            try:
                # Its own session: Ctrl-C at the prompt reaches ollama-web, which stops it and says so.
                self._proc = proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                                     stderr=subprocess.DEVNULL, start_new_session=True)
            except OSError as e:
                note(f"couldn't read it aloud: {e} (`{cmd[0]}` is macOS only)")
                self._queue = []
                return
        if sound:  # it reads it as it plays: deleted once it has ended
            threading.Thread(target=lambda: (proc.wait(), sound.unlink(missing_ok=True)), daemon=True).start()
            proc.stdin.close()
            return
        try:
            proc.communicate(text.encode("utf-8"))  # until it has said them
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
    elif len(sys.argv) == 3 and sys.argv[1] == "tts-serve":
        tts_serve(sys.argv[2])
    elif len(sys.argv) in (2, 3) and sys.argv[1] == "setup":  # install.sh: ready before the first F5 and answer
        data = Path("~/.ollama_web").expanduser()
        data.mkdir(mode=0o700, exist_ok=True)  # owner-only, as ollama-web makes it
        folder = Path(sys.argv[2]) if len(sys.argv) == 3 else data / "voice"
        try:
            voice = Voice(folder)
            voice.model()
            voice.ensure_app()
        except VoiceError as e:
            sys.exit(f"Voice: {e}")
        print("Voice: ready (hold F5 in the chat while you speak)")
        tts = TTS(folder / "tts")
        try:
            if not tts.ready():
                tts.setup()
        except VoiceError as e:
            sys.exit(f"Voices for reading aloud: {e}")
        print(f"Voices for reading aloud: ready (/speak NAME picks one: {', '.join(VOICES)} or {MAC})")
    else:
        sys.exit(__doc__)
