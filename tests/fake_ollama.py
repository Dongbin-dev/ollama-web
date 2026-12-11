"""Fake Ollama API for testing ollama-web: fake_ollama.py PORT LOG.

Models: fake (tools, thinking, vision) and other:7b (no tools/thinking/vision); context 1000 tokens, of which
the system prompt takes none (so the tests don't depend on how long it is).
Replies depend on the last user message:
  boom               HTTP 500                    midboom, drop, chunkdrop, reset   fails mid-answer
  boomonce           HTTP 500 (as Ollama's crashed MLX runner) the first time in a chat, then as anything else
  tool               asks for run_command        websearch      fake_fetch (tests/fake_web.py), then a command
  tool-then-boom     a command, then a failure   bigtool        a command with ~7,000 characters of output
  md                 a Markdown reply            CODE...        a reply with two code blocks
  slow               waits 3 s first             Summarize...   a summary (/compact)
  steerme            waits 2.5 s, then update_plan; after its result "NOT STEERED", or "STEERED BY ..." when a
                     user message (queued while it worked) follows the result
  steerbig           waits 2.5 s, then a command with ~7,000 characters of output, as bigtool
  thinkme            thinks for 1.2 s ("Let me THINK about it. ... Second LINE of thought."), then answers
  flaky              works, then fails the next time (for /retry)
  badimage           read_image pic.png, then fails like Ollama on an image it can't decode
  editme, editslow   write_file made.txt, after the "say why" step; editslow's done-check takes 6 s
  editboom           write_file made.txt, then fails at the "say why" step
  helpme             asks ask_helper (task "COUNT FILES"); the helper's chat ("COUNT FILES") lists the dir, then
                     "HELPER FOUND ...", and the main model answers "MAIN GOT " + the helper's tool result
  helpmany           the same with task "COUNT MANY": a helper that keeps listing even when the tools are off,
                     and answers "HELPER STOPPED" only when asked to in so many words (HELPER_WRAP_UP)
  replay:PATH        streams the text of the file PATH (after 3 s with "slow"; slowly with "crawl")
  drawme, drawbad    draw_diagram with an SVG (drawbad: broken XML)    drawdot   draw_diagram with a Graphviz graph
  webpic URL         show_web_picture URL                 readback   read_image of the last picture shown
  (warm-up)          pre-reading a chat with a message containing "slow-warm-up" takes 5 s
  (compact)          summarizing a chat with a message "slow-compact" takes 4 s first; with "emptysummary" every
                     other summary is empty (thinking only), with "nosummary" every one
  emptystep          every other time a step with no text and no tool call (thinking that breaks off into
                     "</tool_call>", as qwen4's), else "RETRIED OK"
  anything else      "ECHO lines=N chars=M"
Each request is logged to LOG as JSON: model, num_ctx, tool count, tool names, think, system prompt end, messages.
"""
import json, re, socket, struct, sys, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

LOG = open(sys.argv[2], "a")
CAPS = {"fake:latest": ["completion", "tools", "thinking", "vision"], "other:7b": ["completion"]}
INFO = {"fake:latest": {"fake.context_length": 262144}}  # model_info: the context it was trained for
THINKING = {"fake:latest": {"values": [False, "low", "medium", "high", "xhigh", "max"], "default": "high"}}  # as qwen4
MD = ("Here is **the plan** with `code`:\n\n## Steps\n- first *step*\n- second\n\n| Name | Count |\n|---|---|\n"
      "| alpha | 1 |\n| beta | 22 |\n\n```python\nx = **literal**\n```\nDone, see [docs](https://example.com/docs).")


class H(BaseHTTPRequestHandler):
    ctx = {}  # last request's num_ctx per model, reported by /api/ps so --context controls the context size
    def log_message(self, *a): pass

    def send_json(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)

    def do_GET(self):
        if self.path == "/api/tags":
            self.send_json(200, {"models": [{"name": n} for n in CAPS]})
        elif self.path == "/api/ps":
            # Report the last request's num_ctx as the context size, so --context controls it (default 1000).
            ctx = H.ctx
            self.send_json(200, {"models": [{"name": n, "model": n, "context_length": ctx.get(n, 1000)} for n in CAPS]})
        elif self.path == "/api/version":
            self.send_json(200, {"version": "0.0-fake"})
        else:
            self.send_json(404, {"error": "not found"})

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        name = req.get("model", "")
        name = name if ":" in name else name + ":latest"
        if self.path == "/api/show":
            if name in CAPS:
                return self.send_json(200, {"capabilities": CAPS[name], "model_info": INFO.get(name, {}),
                                            **({"thinking": THINKING[name]} if name in THINKING else {})})
            return self.send_json(404, {"error": f"model '{name}' not found"})
        if self.path == "/api/generate" or req.get("_debug_render_only"):  # these load the model too (the warm-up)
            H.ctx[name] = req.get("options", {}).get("num_ctx") or H.ctx.get(name, 1000)
        if self.path == "/api/generate":
            LOG.write(json.dumps({"path": "generate", "model": name, "num_ctx": req.get("options", {}).get("num_ctx"),
                                  "keep_alive": req.get("keep_alive")}) + "\n"); LOG.flush()
            if "SLOW" in req.get("prompt", ""):  # a long pre-read, like a big resumed chat
                time.sleep(5)
            return self.send_json(200, {"response": "", "done": True})
        if req.get("_debug_render_only"):
            slow = "SLOW" if any("slow-warm-up" in (m.get("content") or "") for m in req["messages"]) else ""
            return self.send_json(200, {"_debug_info": {"rendered_template": f"<sys>{slow}OLLAMA_WEB_WARMUP_MARKER<end>"}})
        msgs = req["messages"]
        H.ctx[name] = req.get("options", {}).get("num_ctx") or H.ctx.get(name, 1000)
        LOG.write(json.dumps({"path": "chat", "model": name, "num_ctx": req.get("options", {}).get("num_ctx"),
                              "tools": len(req.get("tools") or []), "tool_names": [t["function"]["name"] for t in req.get("tools") or []],
                              "think": req.get("think"),
                              "system": msgs[0]["content"][-160:] if msgs[0]["role"] == "system" else None,
                              "images": sum(len(m.get("images", [])) for m in msgs),
                              "msgs": [[m["role"], m["content"][:60], m["content"].count("\n") + 1] for m in msgs[1:]]}) + "\n")
        LOG.flush()
        last = msgs[-1]["content"]
        if any(m["role"] == "user" and m["content"] == "badimage" for m in msgs) and any(m.get("images") for m in msgs):
            return self.send_json(500, {"error": "decode image: png: invalid format: not enough pixel data"})
        if last == "flaky":  # works the first time, fails the second (for /retry)
            H.flaky = getattr(H, "flaky", 0) + 1
            if H.flaky % 2 == 0:
                return self.send_json(500, {"error": "flaky failure"})
        if last == "boomonce":  # once per chat (what came before it), so each test's chat gets one failure
            H.boomed = getattr(H, "boomed", set())
            before = json.dumps([m["content"] for m in msgs[1:-1]])
            if before not in H.boomed:
                H.boomed.add(before)
                return self.send_json(500, {"error": "mlx: [metal::malloc] Resource limit (499000) exceeded"})
        if last == "boom":
            return self.send_json(500, {"error": "model runner has unexpectedly stopped"})
        if last in ("chunkdrop", "reset"):
            self.protocol_version = "HTTP/1.1"
            self.send_response(200); self.send_header("Transfer-Encoding", "chunked"); self.end_headers()
            data = (json.dumps({"message": {"role": "assistant", "content": "partial "}}) + "\n").encode()
            self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data)); self.wfile.flush()
            if last == "reset":
                time.sleep(0.3)
                self.connection.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
                self.connection.close()
            else:
                self.connection.shutdown(2)
            return
        self.send_response(200); self.send_header("Content-Type", "application/x-ndjson"); self.end_headers()
        line = lambda o: self.wfile.write((json.dumps(o) + "\n").encode())
        done = lambda used=None: line({"message": {"role": "assistant", "content": ""}, "done": True,
                                       "prompt_eval_count": used if used is not None else sum(len(m["content"]) for m in msgs[1:]) // 4,
                                       "eval_count": 5})
        first_user = next((m["content"] for m in reversed(msgs) if m["role"] == "user"), "")
        if msgs[-1]["role"] == "user" and last in ("COUNT FILES", "COUNT MANY"):  # the helper's first request: list
            call = {"function": {"name": "list_dir", "arguments": {"path": "."}}}
            line({"message": {"role": "assistant", "content": "", "tool_calls": [call]}}); return done(10)
        if msgs[-1]["role"] == "user" and "so the tools are off" in last and any(m["content"] == "COUNT MANY" for m in msgs):
            line({"message": {"role": "assistant", "content": "HELPER STOPPED"}}); return done()
        if msgs[-1]["role"] == "user" and msgs[-2]["role"] == "tool" and any(m["content"] == "steerme" for m in msgs):
            time.sleep(3 if "slowly" in last else 0)
            line({"message": {"role": "assistant", "content": "STEERED BY " + last}}); return done()
        if msgs[-1]["role"] == "tool":
            if first_user == "steerme":
                line({"message": {"role": "assistant", "content": "NOT STEERED"}}); return done()
            if first_user in ("editme", "editslow"):  # a change: ollama-web first asks why, then lets it run
                if "not run yet" in last:
                    call = {"function": {"name": "write_file", "arguments": {"path": "made.txt", "content": "hi\n"}}}
                    line({"message": {"role": "assistant", "content": "BECAUSE made.txt is missing.", "tool_calls": [call]}})
                    return done(10)
                line({"message": {"role": "assistant", "content": "DONE " + last[:40]}}); return done()
            if first_user in ("helpme", "helpmany") and last.startswith("Helper's answer"):  # the main model got the helper's answer
                line({"message": {"role": "assistant", "content": "MAIN GOT " + last[:60]}}); return done()
            if first_user == "COUNT FILES":  # the helper's own chat: read the folder, then answer from it
                if msgs[-1].get("tool_name") == "list_dir":
                    line({"message": {"role": "assistant", "content": "HELPER FOUND " + last[:40]}}); return done()
                call = {"function": {"name": "list_dir", "arguments": {"path": "."}}}
                line({"message": {"role": "assistant", "content": "", "tool_calls": [call]}}); return done(10)
            if first_user == "COUNT MANY":  # a helper that keeps listing, like the real model did, tools off or not
                call = {"function": {"name": "list_dir", "arguments": {"path": "."}}}
                line({"message": {"role": "assistant", "content": "", "tool_calls": [call]}}); return done(10)
            if first_user == "manytools":  # list_dir again and again, until ollama-web asks for a checkpoint
                if "[ollama-web: " in last:
                    turn = max(i for i, m in enumerate(msgs) if m["role"] == "user")
                    n = sum(m["role"] == "tool" for m in msgs[turn:])
                    line({"message": {"role": "assistant", "content": f"CHECKPOINT after {n}"}}); return done()
                call = {"function": {"name": "list_dir", "arguments": {"path": "."}}}
                line({"message": {"role": "assistant", "content": "", "tool_calls": [call]}}); return done(10)
            if first_user == "websearch" and msgs[-1].get("tool_name") == "fake_fetch":  # then ask for a command
                call = {"function": {"name": "run_command", "arguments": {"command": "echo after-web", "cwd": "."}}}
                line({"message": {"role": "assistant", "content": "", "tool_calls": [call]}}); return done(10)
            if first_user == "planme":
                line({"message": {"role": "assistant", "content": "PLANNED " + last.replace("\n", " | ")[:60]}}); return done()
            if first_user == "badplan":
                line({"message": {"role": "assistant", "content": "BADPLAN " + last.replace("\n", " | ")[:60]}}); return done()
            if first_user == "editboom":  # fails at the step after "say why first": nothing ran
                line({"error": "runner crashed before the change"}); return
            if first_user == "tool-then-boom":
                line({"error": "runner crashed after the tool ran"}); return
            line({"message": {"role": "assistant", "content": "TOOL RESULT " + last.replace("\n", " | ")[:100]}}); return done()
        if msgs[-1]["role"] == "user" and "before you finish" in last:  # ollama-web asks for the check
            if any(m["role"] == "user" and m["content"] == "editslow" for m in msgs):
                time.sleep(6)  # a check that takes a while (Ctrl-C stops it)
            line({"message": {"role": "assistant", "content": "CHECKED made.txt"}}); return done()
        if last in ("websearch", "tool-then-boom", "bigtool", "bigtool2", "bigtool3", "bigtool4", "badimage", "listlib", "manytools", "editme", "editslow", "editboom"):
            calls = {"websearch": {"name": "fake_fetch", "arguments": {"url": "https://example.com"}},
                     "editme": {"name": "write_file", "arguments": {"path": "made.txt", "content": "hi\n"}},
                     "editslow": {"name": "write_file", "arguments": {"path": "made.txt", "content": "hi\n"}},
                     "editboom": {"name": "write_file", "arguments": {"path": "made.txt", "content": "hi\n"}},
                     "manytools": {"name": "list_dir", "arguments": {"path": "."}},
                     "listlib": {"name": "list_dir", "arguments": {"path": "lib"}},
                     "badimage": {"name": "read_image", "arguments": {"path": "pic.png"}},
                     "tool-then-boom": {"name": "run_command", "arguments": {"command": "echo side-effect", "cwd": "."}},
                     "bigtool": {"name": "run_command", "arguments": {"command": "python3 -c 'print(\"x\" * 7000)'", "cwd": "."}},
                     "bigtool2": {"name": "run_command", "arguments": {"command": "python3 -c 'print(\"y\" * 1600)'", "cwd": "."}},
                     "bigtool3": {"name": "run_command", "arguments": {"command": "python3 -c 'print(\"z\" * 7000)'", "cwd": "."}},
                     "bigtool4": {"name": "run_command", "arguments": {"command": "python3 -c 'print(\"a\" * 7000)'", "cwd": "."}}}
            line({"message": {"role": "assistant", "content": "", "tool_calls": [{"function": calls[last]}]}}); return done(10)
        if last == "thinkme":  # thinks for a while (in two pieces), then answers
            line({"message": {"role": "assistant", "content": "", "thinking": "Let me THINK about it.\n"}})
            time.sleep(1.2)
            line({"message": {"role": "assistant", "content": "", "thinking": "Second LINE of thought."}})
            line({"message": {"role": "assistant", "content": "THOUGHT ANSWER"}}); return done()
        if last == "slow":
            time.sleep(3)
        if last == "steerbig":
            time.sleep(2.5)
            call = {"function": {"name": "run_command", "arguments": {"command": "python3 -c 'print(\"s\" * 7000)'", "cwd": "."}}}
            line({"message": {"role": "assistant", "content": "", "tool_calls": [call]}}); return done(10)
        if last == "steerme":
            time.sleep(2.5)
            call = {"function": {"name": "update_plan", "arguments": {"steps": [{"step": "look", "status": "doing"}]}}}
            line({"message": {"role": "assistant", "content": "", "tool_calls": [call]}}); return done(10)
        if last.startswith("CODE"):
            line({"message": {"role": "assistant", "content": "Two blocks:\n```sh\necho one\n```\nand\n```python\nprint(2)\n```\n"}}); return done()
        if last == "planme":
            call = {"function": {"name": "update_plan", "arguments": {"steps": [
                {"step": "first", "status": "doing"}, {"step": "second", "status": "todo"}]}}}
            line({"message": {"role": "assistant", "content": "", "tool_calls": [call]}}); return done(10)
        if last == "badplan":
            call = {"function": {"name": "update_plan", "arguments": {"steps": [
                {"step": "x", "status": "maybe"}]}}}
            line({"message": {"role": "assistant", "content": "", "tool_calls": [call]}}); return done(10)
        if last in ("drawme", "drawbad", "drawdot"):
            svg = ('<svg xmlns="http://www.w3.org/2000/svg" width="400" height="200"><rect width="400" height="200" '
                   'fill="white"/><rect x="20" y="70" width="120" height="60" fill="#cde"/><text x="80" y="105">Router'
                   '</text></svg>')
            args = {"drawme": {"title": "Home network!", "svg": svg}, "drawbad": {"title": "bad", "svg": "<svg><rect></svg>"},
                    "drawdot": {"title": "graph", "dot": "digraph { router -> laptop }"}}[last]
            call = {"function": {"name": "draw_diagram", "arguments": args}}
            line({"message": {"role": "assistant", "content": "", "tool_calls": [call]}}); return done(10)
        if last == "readback":  # look again at the picture the last tool result says was shown
            shown = [m for m in msgs if m["role"] == "tool" and "Shown to the user as " in m["content"]]
            path = re.search(r"Shown to the user as (\S+?)[ .]", shown[-1]["content"])[1]
            call = {"function": {"name": "read_image", "arguments": {"path": path}}}
            line({"message": {"role": "assistant", "content": "", "tool_calls": [call]}}); return done(10)
        if last.startswith("webpic "):
            call = {"function": {"name": "show_web_picture", "arguments": {"url": last.split()[1]}}}
            line({"message": {"role": "assistant", "content": "", "tool_calls": [call]}}); return done(10)
        if last == "helpme":  # the main model hands the question to a helper
            call = {"function": {"name": "ask_helper", "arguments": {"task": "COUNT FILES"}}}
            line({"message": {"role": "assistant", "content": "", "tool_calls": [call]}}); return done(10)
        if last == "helpmany":  # a helper that would keep calling tools, stopped by the 40-call limit
            call = {"function": {"name": "ask_helper", "arguments": {"task": "COUNT MANY"}}}
            line({"message": {"role": "assistant", "content": "", "tool_calls": [call]}}); return done(10)
        if last == "tool":
            call = {"function": {"name": "run_command", "arguments": {"command": "echo approved-ok", "cwd": "."}}}
            line({"message": {"role": "assistant", "content": "", "tool_calls": [call]}}); return done(10)
        if last == "midboom":
            line({"message": {"role": "assistant", "content": "partial "}}); line({"error": "runner crashed mid-answer"}); return
        if last == "drop":
            line({"message": {"role": "assistant", "content": "partial "}}); self.wfile.flush(); self.connection.shutdown(2); return
        if last.startswith("Summarize our conversation"):
            time.sleep(4 if any("slow-compact" in (m.get("content") or "") for m in msgs) else 0)  # a chat Ollama reads again
            users = [m["content"] for m in msgs if m["role"] == "user"]
            if "emptysummary" in users:
                H.emptysummary = getattr(H, "emptysummary", 0) + 1
            if "nosummary" in users or "emptysummary" in users and H.emptysummary % 2:
                line({"message": {"role": "assistant", "content": "", "thinking": "I'll sum it up.\n</tool_call>"}})
                return done(10)
            line({"message": {"role": "assistant", "content": f"SUMMARY of {len(msgs) - 2} messages"}}); return done(10)
        if (m := re.search(r"replay:(\S+)", last)) and msgs[-1]["role"] == "user":
            # Stream a file's text as the reply (e.g. a real answer that rendered badly), after a pause like a model's.
            time.sleep(3 if "slow" in last else 0)
            text = open(m[1]).read()
            for i in range(0, len(text), 6):
                line({"message": {"role": "assistant", "content": text[i:i + 6]}}); self.wfile.flush()
                time.sleep(0.02 if "crawl" in last else 0.003)  # crawl: slow enough to type while it streams
            return done(50)
        if last == "emptystep":
            H.emptystep = getattr(H, "emptystep", 0) + 1
            if H.emptystep % 2:
                line({"message": {"role": "assistant", "content": "",
                                  "thinking": 'It shows "qu\n</parameter>\n</function>\n</tool_call>'}})
                return done()
            line({"message": {"role": "assistant", "content": "RETRIED OK"}}); return done()
        if last == "md":
            for i in range(0, len(MD), 4):
                line({"message": {"role": "assistant", "content": MD[i:i + 4]}}); self.wfile.flush(); time.sleep(0.005)
            return done(50)
        line({"message": {"role": "assistant", "content": f"ECHO lines={last.count(chr(10)) + 1} chars={len(last)}"}})
        done()


ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), H).serve_forever()
