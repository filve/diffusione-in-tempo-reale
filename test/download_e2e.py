#!/usr/bin/env python3
"""End-to-end test of the model downloads of sd-server next to the guardian of the fork, on a real server.

No model is needed: the server starts without one. A local HTTPS server, with a certificate the test makes and gives
to sd-server through SSL_CERT_FILE, serves each file slowly, so that a download lasts a few seconds. The openssl
command makes the certificate; the standard library does the rest.

  python3 test/download_e2e.py --server build/bin/sd-server

It checks that:
  - POST /sdcpp/v1/dgl/downloads queues a dgl_download job that reports its bytes while it runs, and the file
    arrives whole;
  - the guardian halting the server (the RAM reported critical) leaves a running download alone, because downloads
    use neither the devices nor the context: the job completes and the server resumes when the signal ends;
  - a client that cancels a running download and waits for it gets the job cancelled at once, and no file;
  - with --autodl on, a DGL job downloads the file its script declares before it takes a context, and the script
    then reads it (the server has no model, so the job runs on a context made for it).
Exit code 0 = all checks passed.
"""
import argparse
import hashlib
import http.server
import json
import os
import secrets
import shutil
import socket
import ssl
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request

failures = 0
FINAL = ("completed", "failed", "cancelled")
CHUNK = 8 * 1024


def check(condition, message):
    global failures
    if condition:
        print("ok:   " + message, flush=True)
    else:
        print("FAIL: " + message, flush=True)
        failures += 1
    return condition


class Abort(Exception):
    """The test cannot go on: what comes next depends on what just failed."""


def wait_until(condition, timeout, interval=0.1):
    started = time.time()
    while time.time() - started < timeout:
        if condition():
            return True
        time.sleep(interval)
    return condition()


class Client:
    def __init__(self, base_url, api_key):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key

    def call(self, method, path, body=None, timeout=60):
        data = None if body is None else json.dumps(body).encode()
        headers = {"Content-Type": "application/json", "Authorization": "Bearer " + self.api_key}
        request = urllib.request.Request(self.base_url + path, data=data, method=method, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                status, payload = response.status, response.read()
        except urllib.error.HTTPError as error:
            status, payload = error.code, error.read()
        try:
            return status, json.loads(payload) if payload else None
        except ValueError:
            return status, payload.decode(errors="replace")

    def job(self, job_id):
        return self.call("GET", "/sdcpp/v1/jobs/" + job_id)[1]


class SlowFiles(http.server.ThreadingHTTPServer):
    """Serves files from memory a chunk at a time, without ranges, over HTTPS."""

    daemon_threads = True

    def __init__(self, certificate, key, delay):
        self.files = {}
        self.delay = delay
        self.stopping = threading.Event()
        super().__init__(("127.0.0.1", 0), SlowFileHandler)
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(certificate, key)
        self.socket = context.wrap_socket(self.socket, server_side=True)


class SlowFileHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_GET(self):
        data = self.server.files.get(self.path)
        if data is None:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Connection", "close")
        self.end_headers()
        try:
            for offset in range(0, len(data), CHUNK):
                if self.server.stopping.is_set():
                    return
                self.wfile.write(data[offset:offset + CHUNK])
                self.wfile.flush()
                time.sleep(self.server.delay)
        except (BrokenPipeError, ConnectionResetError, ssl.SSLError, OSError):
            pass

    def log_message(self, *args):
        pass


def make_certificate(directory):
    certificate = os.path.join(directory, "localhost.pem")
    key = os.path.join(directory, "localhost.key")
    subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout", key, "-out", certificate,
                    "-days", "1", "-subj", "/CN=localhost", "-addext", "subjectAltName=DNS:localhost"],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return certificate, key


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def start_server(args, workdir, certificate, log):
    port = free_port()
    command = [os.path.abspath(args.server), "--listen-ip", "127.0.0.1", "--listen-port", str(port),
               "--api-key", args.api_key, "--model-dir", "models", "--allow-download-host", "localhost",
               "--download-threads", "1", "--autodl", "on"]
    environment = {k: v for k, v in os.environ.items() if k.lower() not in ("https_proxy", "http_proxy", "all_proxy")}
    environment["SSL_CERT_FILE"] = certificate
    environment["NO_PROXY"] = "localhost,127.0.0.1"
    process = subprocess.Popen(command, cwd=workdir, env=environment, stdout=log, stderr=subprocess.STDOUT)
    return process, Client("http://127.0.0.1:%d" % port, args.api_key)


def wait_ready(client, process, timeout):
    started = time.time()
    while time.time() - started < timeout:
        if process.poll() is not None:
            raise Abort("the server stopped at start-up (exit code %s)" % process.returncode)
        try:
            status, health = client.call("GET", "/sdcpp/v1/health", timeout=5)
            if status == 200:
                return health
        except (urllib.error.URLError, OSError):
            pass
        time.sleep(0.3)
    raise Abort("the server was not ready after %d s" % timeout)


def stop_server(process):
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=30)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


class Downloads:
    def __init__(self, files, workdir, port, size):
        self.files = files
        self.workdir = workdir
        self.port = port
        self.size = size

    def declare(self, name, data=None, body="var {\n}\n"):
        """A new file to serve, and the DGL source that declares it."""
        data = secrets.token_bytes(self.size) if data is None else data
        self.files.files["/" + name] = data
        digest = hashlib.sha256(data).hexdigest()
        source = '# version: 0.0.0\n# model-source: path: "models/%s", url: "https://localhost:%d/%s", sha256: %s\n%s' % (
            name, self.port, name, digest, body)
        return source, data, os.path.join(self.workdir, "models", name)


def safetensors_f32(name, values):
    """A safetensors file with one F32 tensor."""
    header = json.dumps({name: {"dtype": "F32", "shape": [len(values)], "data_offsets": [0, 4 * len(values)]}}).encode()
    header += b" " * (-len(header) % 8)
    return struct.pack("<Q", len(header)) + header + struct.pack("<%df" % len(values), *values)


def start_download(client, source):
    status, job = client.call("POST", "/sdcpp/v1/dgl/downloads", {"source": source})
    if status == 501:
        raise Abort("the server was built without HTTPS downloads (OpenSSL 3 was not found at configure time)")
    if status != 202 or not isinstance(job, dict) or "id" not in job:
        raise Abort("the server did not queue the download: %s %s" % (status, job))
    return job


def downloading(client, job_id):
    job = client.job(job_id)
    progress = job.get("progress") or {}
    return job.get("status") == "generating" and progress.get("unit") == "bytes" and (progress.get("completed") or 0) > 0


def run(downloads, client):
    # A download on its own.
    source, data, target = downloads.declare("first.bin")
    job = start_download(client, source)
    check(job.get("kind") == "dgl_download", "a download is queued as a dgl_download job (%s)" % job.get("kind"))
    check(wait_until(lambda: downloading(client, job["id"]), 30), "it reports the bytes it downloads")
    if wait_until(lambda: client.job(job["id"])["status"] in FINAL, 60):
        job = client.job(job["id"])
    check(job.get("status") == "completed" and (job.get("result") or {}).get("paths") == ["models/first.bin"],
          "and completes, naming the file (%s %s)" % (job.get("status"), job.get("result") or job.get("error")))
    on_disk = open(target, "rb").read() if os.path.exists(target) else b""
    check(on_disk == data, "the file arrived whole (%d of %d bytes)" % (len(on_disk), len(data)))

    # The guardian halts the server while a download runs.
    source, data, target = downloads.declare("during-halt.bin")
    job = start_download(client, source)
    if not check(wait_until(lambda: downloading(client, job["id"]), 30), "a second download starts"):
        raise Abort("the download did not start")
    status, body = client.call("POST", "/sdcpp/v1/devices/RAM/pressure",
                               {"level": "critical", "source": "e2e", "reason": "test overheat", "duration_seconds": 3})
    state = body.get("guardian", {}) if isinstance(body, dict) else {}
    check(status == 200 and state.get("halted") is True, "the RAM reported critical halts the server (%s %s)" % (status, body))
    time.sleep(1.0)
    running = client.job(job["id"])
    check(running.get("status") == "generating" and not running.get("cancel_requested"),
          "the halt leaves the download running (%s, cancel requested %s)" % (running.get("status"), running.get("cancel_requested")))
    if wait_until(lambda: client.job(job["id"])["status"] in FINAL, 60):
        job = client.job(job["id"])
    check(job.get("status") == "completed", "and the download completes (%s %s)" % (job.get("status"), job.get("error")))
    on_disk = open(target, "rb").read() if os.path.exists(target) else b""
    check(on_disk == data, "with the whole file (%d of %d bytes)" % (len(on_disk), len(data)))
    check(wait_until(lambda: client.call("GET", "/sdcpp/v1/health")[0] == 200, 30), "the server resumes when the signal ends")

    # A client cancels a running download and waits for it to end.
    source, data, target = downloads.declare("cancelled.bin")
    job = start_download(client, source)
    if not check(wait_until(lambda: downloading(client, job["id"]), 30), "a third download starts"):
        raise Abort("the download did not start")
    started = time.time()
    status, answer = client.call("POST", "/sdcpp/v1/jobs/%s/cancel?wait=10" % job["id"])
    seconds = time.time() - started
    check(status == 200 and isinstance(answer, dict) and answer.get("status") == "cancelled" and seconds < 3.0,
          "cancelling it with ?wait answers 200 with the job cancelled, in %.2f s (%s %s)" % (
              seconds, status, answer.get("status") if isinstance(answer, dict) else answer))
    check(not os.path.exists(target), "and leaves no file behind")

    # A DGL job downloads what its script declares, then the script reads it.
    body = '\nfn main() {\n    return tensor::load("models/values.safetensors", name = "value")\n}\n'
    source, data, target = downloads.declare("values.safetensors", safetensors_f32("value", [1.0, 2.0, 3.0, 4.0]), body)
    status, job = client.call("POST", "/sdcpp/v1/dgl/jobs", {"source": source})
    if not check(status == 202 and isinstance(job, dict) and "id" in job, "a DGL job that needs the file is queued (%s)" % status):
        raise Abort("the DGL job was not queued: %s" % job)
    if wait_until(lambda: client.job(job["id"])["status"] in FINAL, 120):
        job = client.job(job["id"])
    outputs = (job.get("result") or {}).get("outputs") or []
    check(job.get("status") == "completed" and any(output.get("shape") == [4] for output in outputs),
          "it downloads the file, then runs and returns the tensor of 4 values (%s %s)" % (
              job.get("status"), outputs or job.get("error")))
    on_disk = open(target, "rb").read() if os.path.exists(target) else b""
    check(on_disk == data, "the file it downloaded is whole (%d of %d bytes)" % (len(on_disk), len(data)))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--server", required=True, help="the sd-server executable")
    parser.add_argument("--api-key", default="download-e2e-" + secrets.token_hex(8))
    parser.add_argument("--size", type=int, default=64 * CHUNK, help="bytes of each file (default: 512 KiB)")
    parser.add_argument("--delay", type=float, default=0.08, help="seconds between two chunks of 8 KiB (default: 0.08)")
    parser.add_argument("--keep", action="store_true", help="keep the working directory and the server log")
    args = parser.parse_args()
    if shutil.which("openssl") is None:
        print("the openssl command is needed to make the test certificate", file=sys.stderr)
        return 2

    workdir = tempfile.mkdtemp(prefix="download-e2e-")
    os.makedirs(os.path.join(workdir, "models"))
    certificate, key = make_certificate(workdir)
    files = SlowFiles(certificate, key, args.delay)
    threading.Thread(target=files.serve_forever, daemon=True).start()
    log_path = os.path.join(workdir, "server.log")
    process = None
    try:
        with open(log_path, "wb") as log:
            process, client = start_server(args, workdir, certificate, log)
            wait_ready(client, process, 60)
            run(Downloads(files, workdir, files.server_address[1], args.size), client)
    except Abort as error:
        check(False, str(error))
    finally:
        if process is not None:
            stop_server(process)
        files.stopping.set()
        files.shutdown()
        if failures:
            with open(log_path, "rb") as log:
                print("--- server log (last 40 lines) ---")
                print(b"\n".join(log.read().splitlines()[-40:]).decode(errors="replace"))
        if args.keep or failures:
            print("working directory kept: " + workdir)
        else:
            shutil.rmtree(workdir, ignore_errors=True)
    print("\n%s (%d failures)" % ("ALL TESTS PASSED" if failures == 0 else "TESTS FAILED", failures))
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
