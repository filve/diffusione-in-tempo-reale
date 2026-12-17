#!/usr/bin/env python3
"""End-to-end test of the step guard (--step-guard) with a real sd-cli and a real sd-server.

It needs the synthetic SD 1.5 of test/make_sd15_synth.py. The test copies it into a temporary folder and writes
+inf into the bias of the UNet output there: every prediction of that copy is then NaN or infinite, as with a
broken model or LoRA. Most runs are small (64x64, a few steps), so they take little time on a CPU; one is 640x640,
for the start of the guard, which brings a request far above the native size there with a second pass. The
standard library is enough.

  python3 test/step_guard_e2e.py --cli build/bin/sd-cli --server build/bin/sd-server --model /path/to/sd15_synth.safetensors

Extra options for both programs (a backend, ...) go after --extra, one each, for example --extra=--backend
--extra=cpu. Exit code 0 = all checks passed.
"""
import argparse
import json
import os
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import zlib

failures = 0


def check(condition, message):
    global failures
    if condition:
        print("ok:   " + message, flush=True)
    else:
        print("FAIL: " + message, flush=True)
        failures += 1
    return condition


def poison(model, out):
    """Copies the model and writes +inf into model.diffusion_model.out.2.bias."""
    shutil.copyfile(model, out)
    with open(out, "r+b") as handle:
        header_size = struct.unpack("<Q", handle.read(8))[0]
        header = json.loads(handle.read(header_size))
        entry = header["model.diffusion_model.out.2.bias"]
        if entry["dtype"] != "F16":
            raise SystemExit("unexpected dtype of the UNet output bias: %s" % entry["dtype"])
        start, end = entry["data_offsets"]
        handle.seek(8 + header_size + start)
        handle.write(b"\x00\x7c" * ((end - start) // 2))


def grey_png(path, size=64, level=128):
    rows = b"".join(b"\x00" + bytes([level]) * (size * 3) for _ in range(size))

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    with open(path, "wb") as handle:
        handle.write(b"\x89PNG\r\n\x1a\n")
        handle.write(chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)))
        handle.write(chunk(b"IDAT", zlib.compress(rows)))
        handle.write(chunk(b"IEND", b""))


def run_cli(args, model, out, extra=(), size=64):
    command = [args.cli, "-m", model, "-p", "a test", "-W", str(size), "-H", str(size), "-s", "1", "-o", out]
    command += list(extra) + args.extra
    result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=args.timeout)
    return result.returncode, result.stdout.decode("utf-8", errors="replace")


def png_size(path):
    if not os.path.exists(path):
        return None
    with open(path, "rb") as handle:
        header = handle.read(24)
    if header[:8] != b"\x89PNG\r\n\x1a\n":
        return None
    return struct.unpack(">II", header[16:24])


def guard_lines(output):
    return [line for line in output.splitlines() if "step guard:" in line]


def free_port():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def call(url, method, path, body=None, timeout=60):
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(url + path, data=data, method=method, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            status, raw = response.status, response.read()
    except urllib.error.HTTPError as error:
        status, raw = error.code, error.read()
    except (urllib.error.URLError, OSError):
        return 0, None
    try:
        return status, json.loads(raw) if raw else None
    except ValueError:
        return status, None


def run_job(url, body, timeout):
    status, job = call(url, "POST", "/sdcpp/v1/img_gen", body)
    if status != 202 or not job:
        return None
    started = time.time()
    while time.time() - started < timeout:
        _, state = call(url, "GET", "/sdcpp/v1/jobs/" + job["id"])
        if state and state.get("status") in ("completed", "failed", "cancelled"):
            return state
        time.sleep(0.5)
    return None


def check_server(args, model, log_path):
    port = free_port()
    url = "http://127.0.0.1:%d" % port
    command = [args.server, "-m", model, "--listen-ip", "127.0.0.1", "--listen-port", str(port)] + args.extra
    with open(log_path, "wb") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        try:
            started = time.time()
            ready = False
            while time.time() - started < args.timeout and process.poll() is None:
                status, health = call(url, "GET", "/sdcpp/v1/health", timeout=5)
                if status == 200 and health and health.get("status") in ("ok", "degraded"):
                    ready = True
                    break
                time.sleep(0.5)
            if not check(ready, "sd-server starts with the poisoned model"):
                return
            request = {"prompt": "a test", "width": 64, "height": 64, "seed": 1, "sample_params": {"sample_steps": 4}}
            job = run_job(url, request, args.timeout)
            error = (job or {}).get("error") or {}
            check(job is not None and job.get("status") == "failed" and error.get("code") == "step_guard" and
                  "NaN" in (error.get("message") or ""),
                  "a job stopped by the guard fails with the code step_guard and the reason (got %s, %s)" %
                  ((job or {}).get("status"), error))
            status, health = call(url, "GET", "/sdcpp/v1/health", timeout=5)
            check(status == 200 and health and health.get("status") == "ok",
                  "the stop is not a fault of the server: health stays ok (got %s %s)" %
                  (status, (health or {}).get("status")))
            status, body = call(url, "POST", "/sdapi/v1/txt2img",
                                {"prompt": "a test", "width": 64, "height": 64, "steps": 4, "seed": 1},
                                timeout=args.timeout)
            check(status == 422 and body and body.get("code") == "step_guard",
                  "a synchronous request it stops answers 422 with the code step_guard (got %s %s)" %
                  (status, (body or {}).get("code")))
            job = run_job(url, dict(request, step_guard="off"), args.timeout)
            check(job is not None and job.get("status") == "completed",
                  "the next job, with step_guard off, is served (got %s)" % (job or {}).get("status"))
        finally:
            process.terminate()
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--cli", required=True)
    parser.add_argument("--server", required=True)
    parser.add_argument("--model", required=True, help="synthetic SD 1.5 from test/make_sd15_synth.py")
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--extra", action="append", default=[])
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="step_guard_e2e_") as work:
        poisoned = os.path.join(work, "poisoned.safetensors")
        poison(args.model, poisoned)
        out = os.path.join(work, "out.png")

        code, output = run_cli(args, poisoned, out, ["--steps", "4"])
        check(code != 0 and not os.path.exists(out), "a run that predicts NaN fails, without an image (exit %d)" % code)
        lines = guard_lines(output)
        check(bool(lines) and "NaN" in lines[0] and "step 1 of 4" in lines[0] and "--step-guard warn" in lines[0],
              "it stops at the first step and says why: %s" % (lines[:1] or "no step guard line"))
        check(any("generate failed (step_guard:" in line for line in output.splitlines()),
              "and the failure reaches sd-cli with the code step_guard")

        code, output = run_cli(args, poisoned, out, ["--steps", "4", "--step-guard", "warn"])
        check(code == 0 and os.path.exists(out) and len(guard_lines(output)) == 1,
              "with --step-guard warn the run finishes, with one warning (exit %d, %d lines)" % (code, len(guard_lines(output))))
        if os.path.exists(out):
            os.remove(out)

        code, output = run_cli(args, poisoned, out, ["--steps", "4", "--step-guard", "off"])
        check(code == 0 and not guard_lines(output), "with --step-guard off the guard says nothing (exit %d)" % code)

        code, output = run_cli(args, poisoned, out, ["--steps", "4", "--step-guard", "maybe"])
        check(code != 0, "an unknown --step-guard value is refused (exit %d)" % code)

        code, output = run_cli(args, args.model, out, ["--steps", "8"])
        check(code == 0 and not guard_lines(output), "a normal run of 8 steps is not touched (exit %d)" % code)

        code, output = run_cli(args, args.model, out, ["--steps", "4", "--sampling-method", "heun"])
        check(code == 0 and not guard_lines(output), "heun, two model evaluations per step, is not touched (exit %d)" % code)

        grey = os.path.join(work, "grey.png")
        grey_png(grey)
        code, output = run_cli(args, args.model, out, ["--steps", "8", "-i", grey, "--strength", "0.3"])
        check(code == 0 and not guard_lines(output), "image to image from a grey picture is not touched (exit %d)" % code)

        code, output = run_cli(args, args.model, out,
                               ["--steps", "2", "--hires", "--hires-scale", "2", "--hires-steps", "1"])
        check(code == 0 and not guard_lines(output), "a run with a second pass is not touched (exit %d)" % code)

        # 640x640 is more than 1.5 times the pixels of 512x512, the size SD 1.x is trained for. The latent upscaler
        # keeps the run short on a CPU, and checks that an upscaler given on the command line stays.
        if os.path.exists(out):
            os.remove(out)
        code, output = run_cli(args, args.model, out, ["--steps", "1", "--hires-upscaler", "Latent"], size=640)
        lines = guard_lines(output)
        check(code == 0 and png_size(out) == (640, 640) and
              any("generating 512x512 and reaching 640x640 with a second pass (latent, 1 step," in line for line in lines),
              "a request far above the native size is composed at 512x512 and reaches 640x640 with a second pass "
              "(exit %d, %s, %s)" % (code, png_size(out), lines[:1] or "no step guard line"))

        code, output = run_cli(args, args.model, out, ["--steps", "1", "--cfg-scale", "1"])
        check(code == 0 and any("--cfg-scale 1.0" in line for line in guard_lines(output)),
              "--cfg-scale 1 on SD 1.x gives a warning, and the run goes on (exit %d)" % code)

        check_server(args, poisoned, os.path.join(work, "server.log"))

    print("\n%s (%d failures)" % ("ALL TESTS PASSED" if failures == 0 else "TESTS FAILED", failures))
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
