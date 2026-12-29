#!/usr/bin/env python3
"""Chat with a packed INT4 or GGUF target, image encoder and DFlash-2 assistant."""
import argparse
import json
import re
import signal
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from glimmer_protocol import Channels, Policy, fail, history

MODEL = "muse-glimmer"
EFFORTS = ("low", "medium", "high", "xhigh")


class ChatFormat:
    def __init__(self, root):
        from jinja2.sandbox import ImmutableSandboxedEnvironment
        from tokenizers import Tokenizer

        target = root / "packed-int4"
        self.tok = Tokenizer.from_file(str(target / "tokenizer.json"))
        self.bos = json.loads((target / "tokenizer_config.json").read_text())["bos_token"]
        source = (target / "chat_template.jinja").read_text()
        # Generation spans mark training labels only. Retain their whitespace rules.
        source = re.sub(r"{%- (?:end)?generation %}", "{%- set span = true %}", source)
        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
        env.globals["raise_exception"] = fail
        self.template = env.from_string(source)

    def encode(self, messages, effort, date=None, policy=None, images=None):
        if effort not in EFFORTS:
            fail("unsupported reasoning_effort")
        policy = policy or Policy({})
        messages = history(messages, images)
        # The native template has no tool_choice or thinking switch.
        # Restrict available schemas and prime the corresponding recipient.
        if policy.required:
            messages.append(dict(role="developer", content=(
                "You must call the appropriate provided function(s) now. "
                "Use a separate message for each call. Do not answer directly.")))
        if policy.tools and not policy.parallel:
            messages.append(dict(role="developer", content="Use at most one function call in this turn."))
        text = self.template.render(
            messages=messages, tools=policy.tools,
            reasoning_effort=effort, add_generation_prompt=True, bos_token=self.bos,
            current_date=date or datetime.now(timezone.utc).date().isoformat())
        return self.tok.encode(text + policy.prefix, add_special_tokens=False).ids

    def decode(self, ids, policy=None):
        channels = Channels(policy or Policy({}), lambda delta: None)
        channels.feed(self.tok.decode(ids, skip_special_tokens=False))
        return channels.finish()[0]


def _number(value):
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def timings_from_row(row, prompt_tokens, generated):
    """`timings` in llama.cpp's names, from the engine's final row.

    The engine reports durations in seconds (`pp_s` prefill, `seconds` decode);
    rates are derived here. The engine's own keys (`pp_s`, `seconds`, `tok_s`,
    `cached_tokens`, `rounds`, `tau`, `ms`, `prefill`, …) are kept alongside
    the llama.cpp names, so existing clients keep reading them. `draft_n` is
    not reported by the engine, so only `draft_n_accepted` is given:
    (generated - 1) - rounds, omitted if negative. The decode rate matches
    the runner's `tok_s`: (generated - 1) / seconds, first token to last, so
    a one-token reply has no rate.
    """
    timings = {key: value for key, value in row.items() if key != "ids"}
    cache_n = int(row.get("cached_tokens") or 0)
    cache_n = max(0, min(cache_n, prompt_tokens))
    prompt_n = prompt_tokens - cache_n
    pp_s, seconds = _number(row.get("pp_s")), _number(row.get("seconds"))
    prompt_ms = round(pp_s * 1000, 1) if pp_s is not None else None
    predicted_ms = round(seconds * 1000, 1) if seconds is not None else None
    if pp_s is not None:
        timings["prefill_ms"] = pp_s * 1000
    timings.update({"cache_n": cache_n, "prompt_n": prompt_n, "prompt_ms": prompt_ms,
                    "prompt_per_token_ms": round(prompt_ms / prompt_n, 3)
                    if prompt_n and prompt_ms is not None else None,
                    "prompt_per_second": round(prompt_n / pp_s, 1)
                    if prompt_n and pp_s and pp_s > 0 else None,
                    "predicted_n": generated, "predicted_ms": predicted_ms,
                    "predicted_per_token_ms": round(seconds * 1000 / (generated - 1), 3)
                    if generated > 1 and seconds is not None else None,
                    "predicted_per_second": round((generated - 1) / seconds, 1)
                    if generated > 1 and seconds and seconds > 0 else None})
    rounds = row.get("rounds")
    if isinstance(rounds, int) and not isinstance(rounds, bool) and rounds > 0 and generated > 1:
        accepted = (generated - 1) - rounds
        if accepted >= 0:
            timings["draft_n_accepted"] = accepted
        timings["draft_rounds"] = rounds
    if _number(row.get("ms")) is not None:
        timings["ms_per_round"] = row["ms"]
    if isinstance(row.get("prefill"), int) and not isinstance(row.get("prefill"), bool):
        timings["prefill_chunk"] = row["prefill"]
    return timings


class Runner:
    def __init__(self, args):
        self.args = args
        self.format = ChatFormat(args.model_dir)
        self.vision = None
        cmd = [str(args.runner.resolve()), str(args.model_dir), "--serve-stdio",
               "--gpus", str(args.gpus)]
        if args.capacity is not None:
            cmd.extend(["--capacity", str(args.capacity)])
        if getattr(args, "gpu_embed", False):
            cmd.append("--gpu-embed")
        if getattr(args, "no_draft", False):
            cmd.append("--no-draft")
        if getattr(args, "no_prompt_cache", False):
            cmd.append("--no-prompt-cache")
        for flag in ("cvec", "cvec_scale", "cvec_layers", "gguf", "draft_gguf", "kv_type", "vram_budget"):
            value = getattr(args, flag, None)
            if value is not None:
                cmd.extend(["--" + flag.replace("_", "-"), str(value)])
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     text=True, bufsize=1)
        try:
            ready = self.read()
            if not ready.get("ready"):
                raise RuntimeError("runner failed to initialize")
            if isinstance(ready.get("capacity"), int) and ready["capacity"] > 0:
                self.args.capacity = ready["capacity"]
            elif self.args.capacity is None:
                raise RuntimeError("runner did not report its capacity")
        except BaseException:
            self.close()
            raise

    def read(self):
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("runner exited")
        return json.loads(line)

    def close(self):
        try:
            if self.proc.poll() is None:
                self.proc.stdin.write("QUIT\n")
        except BrokenPipeError:
            pass
        try:
            self.proc.stdin.close()
        except BrokenPipeError:
            pass
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
        self.proc.stdout.close()

    def complete(self, request, send=None):
        if not isinstance(request, dict):
            fail("expected a JSON object")
        if request.get("model", MODEL) != MODEL:
            fail("unknown model")
        if request.get("n", 1) != 1 or request.get("response_format"):
            fail("expected one completion without response_format")
        stream = request.get("stream", False)
        opts = request.get("stream_options")
        if opts is None:
            opts = {}
        if type(stream) is not bool or not isinstance(opts, dict):
            fail("invalid stream options")
        if type(opts.get("include_usage", False)) is not bool:
            fail("include_usage must be boolean")
        if stream and send is None:
            fail("stream requires an event sink")
        limit = request.get("max_completion_tokens", request.get("max_tokens", self.args.max_tokens))
        if type(limit) is not int or not 1 <= limit <= 16384:
            fail("max_tokens must be an integer in [1,16384]")
        policy = Policy(request)
        effort = request.get("reasoning_effort", self.args.reasoning_effort)
        urls = []
        ids = self.format.encode(request.get("messages"), effort, policy=policy, images=urls)
        if urls:
            if self.vision is None:
                from glimmer_vision import Vision
                self.vision = Vision(self.args.model_dir, self.args.vision_device)
            ids, images = self.vision.prepare(ids, urls, self.format.tok)
        if len(ids) + limit + 16 > self.args.capacity:
            fail("prompt and output exceed capacity minus 16 reserved tokens")
        params = {k: request[k] for k in ("temperature", "top_k", "top_p", "min_p", "seed")
                  if request.get(k) is not None}
        if "seed" in params and (type(params["seed"]) is not int or
                                 not -(2**63) <= params["seed"] < 2**64):
            fail("seed must be a 64-bit integer")
        feedback = bool(policy.stops)
        reuse = not self.args.no_prompt_cache and bool(request.get("cache_prompt", request.get("prefix_cache", True)))
        params.update(ids=ids, max_tokens=limit, stream=stream or feedback,
                      feedback=feedback, reuse=reuse)
        meta = dict(id="chatcmpl-" + uuid.uuid4().hex, created=int(time.time()), model=MODEL)

        def chunk(delta, finish=None):
            if stream:
                send(dict(**meta, object="chat.completion.chunk",
                          choices=[dict(index=0, delta=delta, finish_reason=finish)]))

        channels = Channels(policy, chunk)
        from tokenizers.decoders import DecodeStream
        decoder = DecodeStream(skip_special_tokens=False)
        if urls:
            params["image_rows"] = sum(h * w for _, _, (h, w) in images)
            payload, vision_stats = self.vision.features(images)
            if len(payload) != params["image_rows"] * 6656 * 2:
                raise RuntimeError("unexpected image embedding size")
        self.proc.stdin.write(json.dumps(params, allow_nan=False) + "\n")
        row = self.read()
        if "error" in row:
            fail(row["error"])
        if urls:
            if row.get("image_bytes") != len(payload):
                raise RuntimeError("incompatible image protocol")
            self.proc.stdin.buffer.write(payload)
            self.proc.stdin.buffer.flush()
            row = self.read()
        # Always drain the current response on disconnect or malformed output.
        # A subsequent client must never consume the previous turn's IDs.
        try:
            chunk({"role": "assistant"})
            while "delta" in row:
                text = "".join(decoder.step(self.format.tok, i) or "" for i in row["delta"])
                channels.feed(text)
                if feedback:
                    self.proc.stdin.write("stop\n" if channels.stopped else "next\n")
                row = self.read()
        finally:
            while "delta" in row and self.proc.poll() is None:
                if feedback:
                    self.proc.stdin.write("stop\n")
                row = self.read()
        output = row.pop("ids")
        if not params["stream"]:
            channels.feed(self.format.tok.decode(output, skip_special_tokens=False))
        message, finish = channels.finish()
        timings = timings_from_row(row, len(ids), len(output))
        usage = dict(prompt_tokens=len(ids), completion_tokens=len(output),
                     total_tokens=len(ids) + len(output),
                     prompt_tokens_details=dict(cached_tokens=timings["cache_n"]))
        if urls:
            timings.update(vision_stats)
        if stream:
            send(dict(**meta, object="chat.completion.chunk",
                      choices=[dict(index=0, delta={}, finish_reason=finish)], timings=timings))
            if opts.get("include_usage"):
                send(dict(**meta, object="chat.completion.chunk", choices=[], usage=usage, timings=timings))
            return
        return dict(**meta, object="chat.completion",
                    choices=[dict(index=0, message=message, finish_reason=finish)],
                    usage=usage, timings=timings)


class Handler(BaseHTTPRequestHandler):
    def handle(self):
        try:
            super().handle()
        except (BrokenPipeError, ConnectionResetError):
            # A client can leave while queued behind another completion.
            self.close_connection = True

    def setup(self):
        super().setup()
        self.connection.settimeout(30)

    def reply(self, status, body):
        data = json.dumps(body, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def error(self, status, message):
        self.reply(status, {"error": {"message": message, "code": status}})

    def do_GET(self):
        if self.path == "/health":
            ok = self.server.runner.proc.poll() is None
            self.reply(200 if ok else 503, {"status": "ok" if ok else "offline"})
        elif self.path == "/v1/models":
            self.reply(200, dict(object="list", data=[
                dict(id=MODEL, object="model", created=0, owned_by="local")]))
        else:
            self.error(404, "unknown endpoint")

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            return self.error(404, "unknown endpoint")
        started = False

        def event(value):
            nonlocal started
            if not started:
                started = True
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
            data = json.dumps(value) if value is not None else "[DONE]"
            self.wfile.write(("data: " + data + "\n\n").encode())
            self.wfile.flush()

        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= 16 << 20:
                fail("expected a nonempty request up to 16 MiB")
            result = self.server.runner.complete(json.loads(self.rfile.read(size)), event)
            if started:
                return event(None)
        except (ValueError, RecursionError) as exc:
            if started:
                event(dict(error=dict(message=str(exc), code=400)))
                return event(None)
            return self.error(400, str(exc))
        except (RuntimeError, OSError) as exc:
            if started:
                return
            return self.error(503, str(exc))
        self.reply(200, result)


def chat(runner, prompt):
    history = []
    while True:
        try:
            text = prompt if prompt is not None else input("> ")
        except EOFError:
            return
        history.append({"role": "user", "content": text})
        try:
            response = runner.complete({"messages": history})
        except ValueError as exc:
            history.pop()
            if prompt is not None:
                raise
            print(exc, file=sys.stderr)
            continue
        choice = response["choices"][0]
        answer = choice["message"]["content"]
        print(answer, flush=True)
        stats = response["timings"]
        rate = stats.get("predicted_per_second")
        print(f"{response['usage']['completion_tokens']} tokens, "
              f"{rate:.2f} tok/s decode" if rate is not None else "decode rate unknown", end="", file=sys.stderr)
        if stats.get("wall_s") is not None:
            print(f", {stats['wall_s']:.3f} s total", end="", file=sys.stderr)
        print(f", {choice['finish_reason']}", file=sys.stderr)
        if prompt is not None:
            return
        history.append(dict(role="assistant", content=answer))


def default_runner():
    roots = (Path(__file__).parent, Path("build/glimmer/sm86"))
    for name in ("tundra-glimmer-sm86", "strata-glimmer-sm86"):
        for root in roots:
            if (root / name).is_file():
                return root / name
    build = Path(__file__).resolve().parent / "../../../build"
    runners = list(build.glob("ampere-*/glimmer/sm86/tundra-glimmer-sm86"))
    if len(runners) == 1:
        return runners[0].resolve()
    return roots[1] / "tundra-glimmer-sm86"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("chat", "serve"))
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--gguf", type=Path, help="Target GGUF; the tokenizer still comes from --model-dir")
    parser.add_argument("--draft-gguf", type=Path, help="DFlash-2 Q4_K instead of packed-int4-assistant")
    parser.add_argument("--no-draft", action="store_true", help="GGUF target alone, saves about 2.2 GiB")
    parser.add_argument("--kv-type", "--kv", dest="kv_type",
                        type=lambda s: s.strip().lower(),
                        choices=("auto", "fp16", "f16", "bf16",
                                 "fp8", "fp8_e4m3", "e4m3", "fp8_e4m3fn",
                                 "q8", "int8", "q8_0", "i8",
                                 "q4", "int4", "q4_0", "q4_1", "i4"),
                        help="Global KV cache format (default: auto -> q8 for GGUF, q4 for packed INT4)")
    parser.add_argument("--vram-budget", help="Fit the KV type and prefill width, for example 12G")
    parser.add_argument("--gpu-embed", action="store_true", help="Keep GGUF token embeddings on each device")
    parser.add_argument("--runner", type=Path, default=default_runner())
    parser.add_argument("--gpus", type=int, choices=(1, 2, 4), default=1)
    parser.add_argument("--vision-device", choices=("auto", "gpu", "cpu"), default="auto")
    parser.add_argument("--capacity", "--max-context", "--max-ctx", type=int,
                        help="Fixed capacity. By default the runner targets 262144 and can step down to fit")
    parser.add_argument("--no-prompt-cache", action="store_true",
                        help="Disable KV prefix cache reuse between turns")
    parser.add_argument("--prompt-cache", choices=(0, 1), type=int, default=1)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--reasoning-effort", choices=EFFORTS, default="low")
    parser.add_argument("--cvec", type=Path)
    parser.add_argument("--cvec-scale", type=float)
    parser.add_argument("--cvec-layers")
    parser.add_argument("--prompt")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18000)
    args = parser.parse_args()
    args.no_prompt_cache = args.no_prompt_cache or not args.prompt_cache
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    runner = Runner(args)
    try:
        if args.command == "chat":
            chat(runner, args.prompt)
        else:
            with HTTPServer((args.host, args.port), Handler) as server:
                server.runner = runner
                print(f"Serving on {server.server_address}", file=sys.stderr, flush=True)
                server.serve_forever()
    finally:
        runner.close()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
