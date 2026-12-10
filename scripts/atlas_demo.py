"""Start a private Atlas scheduler and run a real job in a temporary workspace."""

import argparse
import json
import re
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from contextlib import ExitStack
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROMPT = "The capital of France is"


def run(bins: Path, model: Path, image: str | None) -> dict:
    with socket.socket() as a, socket.socket() as b:
        a.bind(("127.0.0.1", 0))
        b.bind(("127.0.0.1", 0))
        grpc, http = (f"127.0.0.1:{s.getsockname()[1]}" for s in (a, b))
    worker_id = "docker-demo" if image else "inference-demo"
    client = [str(bins / "atlas"), "--server", grpc]
    with tempfile.TemporaryDirectory(prefix="atlas-compute-") as tmp, ExitStack() as cleanup:
        scratch = Path(tmp)

        def launch(binary: str, *opts: str) -> subprocess.Popen:
            log = cleanup.enter_context((scratch / f"{binary}.log").open("x"))
            child = subprocess.Popen(
                [str(bins / binary), *opts], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT
            )

            def stop() -> None:
                if child.poll() is None:
                    child.terminate()
                    try:
                        child.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        child.kill()
                        child.wait()

            cleanup.callback(stop)
            return child

        server = launch("atlas-server", "--listen", grpc, "--http", http, "--db", str(scratch / "atlas.db"))
        try:
            for _ in range(40):
                if server.poll() is not None:
                    raise RuntimeError("Atlas server exited before readiness")
                try:
                    with urllib.request.urlopen(f"http://{http}/ready", timeout=1):
                        break
                except OSError:
                    time.sleep(0.15)
            else:
                raise RuntimeError("Atlas server did not become ready")

            worker = launch(
                "atlas-worker", "--scheduler", grpc, "--id", worker_id,
                "--cpu", "2", "--memory", "3GB", "--executor", "docker" if image else "process",
            )
            for _ in range(40):
                if worker.poll() is not None:
                    raise RuntimeError("Atlas worker exited before registering")
                status = subprocess.check_output([*client, "workers"], cwd=ROOT, timeout=4, text=True)
                if re.search(rf"^{worker_id}\s+HEALTHY\b", status, re.MULTILINE):
                    break
                time.sleep(0.15)
            else:
                raise RuntimeError("Atlas worker did not become ready")

            options = ["--image", image] if image else []
            workload = ["sh", "-c", "printf 'atlas Docker executor OK\\n'"] if image else [
                sys.executable, "-m", "atlas_compute", "generate", "--model", str(model),
                "--prompt", PROMPT, "--new-tokens", "8",
            ]
            completed = subprocess.run(
                [*client, "submit", "--wait", "--cpu", "2", "--memory", "2GB", "--timeout", "45s",
                 "--max-attempts", "1", *options, "--", *workload],
                check=False, cwd=ROOT, timeout=75, text=True, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
            )
            if completed.returncode or not re.search(
                r"^state\s+SUCCEEDED$", completed.stdout, re.MULTILINE
            ):
                raise RuntimeError(completed.stdout)
            _, marker, output = completed.stdout.partition(") output ---\n")
            if not marker:
                raise RuntimeError("Atlas did not return the job's output")
            if image:
                if output.strip() != "atlas Docker executor OK":
                    raise RuntimeError(f"unexpected container output: {output!r}")
                return {"state": "SUCCEEDED", "executor": "docker", "image": image, "stdout": output.strip()}
            decoded = json.loads(output)
            if not decoded["token_ids"] or decoded["kv_pages_in_use"] != 0:
                raise RuntimeError("the inference job did not generate or release its pages")
            return {"state": "SUCCEEDED", "executor": "process", "prompt": PROMPT, "inference": decoded}
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError):
            for log_path in scratch.glob("*.log"):
                print(f"{log_path.name}:\n{log_path.read_text()[-4000:]}", file=sys.stderr)
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binaries", type=Path, default=ROOT / ".artifacts")
    parser.add_argument("--model", type=Path, default=ROOT / ".artifacts/smollm2")
    parser.add_argument("--docker-image", help="run a container smoke test instead of inference")
    args = parser.parse_args()
    print(json.dumps(run(args.binaries.resolve(), args.model.resolve(), args.docker_image), indent=2))
