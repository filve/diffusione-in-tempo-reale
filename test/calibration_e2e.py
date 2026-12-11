#!/usr/bin/env python3
"""End-to-end test of --profile calibrate with a real sd-cli and a real sd-server.

It needs a real model; the synthetic SD 1.5 of test/make_sd15_synth.py is enough. The runs are small (64x64, 6
steps), so the trials take little time even on a CPU. The measurements go to a file in a temporary folder, never
to the cache folder of the user. The standard library is enough.

  python3 test/calibration_e2e.py --cli build/bin/sd-cli --server build/bin/sd-server --model /path/to/model.safetensors

Extra options for both programs (a backend, --flash-attn, ...) go after --extra, one each, for example
--extra=--backend --extra=cpu. Exit code 0 = all checks passed.
"""
import argparse
import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

failures = 0


def check(condition, message):
    global failures
    if condition:
        print("ok:   " + message, flush=True)
    else:
        print("FAIL: " + message, flush=True)
        failures += 1
    return condition


def read_plans(path):
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return None


CHOICE = re.compile(r"calibration: ((?:max|balanced|lite|lite-disk|lite-hybrid|lite-cpu)(?:\+offload)?), the ")


def chosen_profile(output):
    for line in output.splitlines():
        match = CHOICE.search(line)
        if match:
            return match.group(1)
    return None


def run_cli(args, plan, out, extra=(), size=64):
    command = [args.cli, "-m", args.model, "-p", "a calibration test", "-W", str(size), "-H", str(size),
               "--steps", "6", "-o", out, "--profile", "calibrate", "--calibration-file", plan]
    command += list(extra) + args.extra
    started = time.time()
    result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=args.timeout)
    output = result.stdout.decode(errors="replace")
    return result.returncode, output, time.time() - started


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def health(url):
    try:
        with urllib.request.urlopen(url + "/sdcpp/v1/health", timeout=5) as response:
            return response.status, json.loads(response.read())
    except (urllib.error.URLError, OSError, ValueError):
        return None, None


def run_server(args, plan, log_path):
    """Starts the server with --profile calibrate, waits until it serves, and returns its log and /health."""
    port = free_port()
    url = "http://127.0.0.1:%d" % port
    command = [args.server, "-m", args.model, "--listen-ip", "127.0.0.1", "--listen-port", str(port),
               "-W", "64", "-H", "64", "--steps", "6", "--profile", "calibrate", "--calibration-file", plan]
    command += args.extra
    with open(log_path, "wb") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        state = None
        try:
            started = time.time()
            while time.time() - started < args.timeout:
                if process.poll() is not None:
                    break
                status, body = health(url)
                if status == 200 and body.get("status") in ("ok", "degraded"):
                    state = body
                    break
                time.sleep(0.5)
        finally:
            process.terminate()
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
    with open(log_path, encoding="utf-8", errors="replace") as handle:
        return handle.read(), state


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cli", required=True)
    parser.add_argument("--server", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--timeout", type=int, default=900, help="seconds each run may take (default 900)")
    parser.add_argument("--extra", action="append", default=[])
    args = parser.parse_args()

    work = tempfile.mkdtemp(prefix="calibration_e2e_")
    plan = os.path.join(work, "plans", "calibration.json")
    out = os.path.join(work, "out.png")

    code, output, seconds = run_cli(args, plan, out)
    print("first run: %.0f s" % seconds, flush=True)
    check(code == 0 and os.path.isfile(out), "sd-cli: the first run with --profile calibrate generates the image")
    check("calibration: trial 1, profile" in output, "sd-cli: the first run measures")
    chosen = chosen_profile(output)
    check(chosen is not None, "sd-cli: the log names the profile it chose (%s)" % chosen)
    plans = read_plans(plan)
    check(plans is not None and plans.get("format") == 1 and len(plans.get("plans", [])) == 1 and
          len(plans["plans"][0].get("trials", [])) >= 1 and plans["plans"][0]["trials"][0].get("ok") is True,
          "sd-cli: the measurements are saved, in a folder it creates")
    if not check(code == 0, "sd-cli: the first run works, the rest of the test builds on it"):
        print(output[-4000:])
        return 1

    os.remove(out)
    code, output, seconds = run_cli(args, plan, out)
    print("second run: %.0f s" % seconds, flush=True)
    check(code == 0 and os.path.isfile(out), "sd-cli: the second run generates the image")
    check("calibration: measurements of" in output and "calibration: trial" not in output,
          "sd-cli: the second run uses the saved measurements without a trial")
    check(chosen_profile(output) == chosen, "sd-cli: and chooses the same profile")

    code, output, _ = run_cli(args, plan, out, ["--recalibrate"])
    check(code == 0 and "calibration: trial 1, profile" in output, "sd-cli: --recalibrate measures again")
    plans = read_plans(plan)
    check(plans is not None and len(plans["plans"]) == 1, "sd-cli: measuring again replaces the plan of the request")

    code, output, _ = run_cli(args, plan, out, size=128)
    check(code == 0 and "calibration: trial 1, profile" in output, "sd-cli: another image size is measured on its own")
    plans = read_plans(plan)
    check(plans is not None and len(plans["plans"]) == 2, "sd-cli: the plan of the other size is kept next to the first")

    with open(plan, "w", encoding="utf-8") as handle:
        handle.write("{damaged")
    code, output, _ = run_cli(args, plan, out)
    plans = read_plans(plan)
    check(code == 0 and "calibration: trial 1, profile" in output and plans is not None and len(plans["plans"]) == 1,
          "sd-cli: a damaged file of measurements is measured again and written over")

    result = subprocess.run([args.cli, "-m", args.model, "-p", "x", "--recalibrate", "-o", out] + args.extra,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=args.timeout)
    check(result.returncode != 0 and b"--recalibrate goes with --profile calibrate" in result.stdout,
          "sd-cli: --recalibrate without --profile calibrate is refused")

    server_plan = os.path.join(work, "server.json")
    log, state = run_server(args, server_plan, os.path.join(work, "server1.log"))
    server_chosen = chosen_profile(log)
    check(state is not None, "sd-server: starts with --profile calibrate")
    check("calibration: trial 1, profile" in log and server_chosen is not None,
          "sd-server: measures the default request at start (%s)" % server_chosen)
    check(state is not None and server_chosen is not None and
          state.get("profile") == server_chosen.split("+")[0] and state.get("base_profile") == state.get("profile"),
          "sd-server: serves with the profile it chose")
    log, state = run_server(args, server_plan, os.path.join(work, "server2.log"))
    check(state is not None and "calibration: measurements of" in log and "calibration: trial" not in log,
          "sd-server: the next start uses the saved measurements")

    if failures == 0:
        print("all calibration end-to-end checks passed")
        return 0
    print("%d calibration end-to-end checks failed; files in %s" % (failures, work))
    return 1


if __name__ == "__main__":
    sys.exit(main())
