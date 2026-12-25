"""Serve each checkpoint with vLLM, run all evaluations against it, then shut it down.

    python -m evaluation.run_all --models base=unsloth/Qwen2.5-1.5B-Instruct,sft=outputs/sft/merged,grpo=outputs/grpo/merged

T4 / V100 do not support bfloat16, so the server is started with `--dtype half` by default.
Server logs go to results/vllm_<name>.log; the last lines are printed if it fails to start.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
import urllib.request

from .common import RESULTS


def wait_ready(port: int, proc: subprocess.Popen, timeout: int) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            return False
        try:
            urllib.request.urlopen(f"http://localhost:{port}/v1/models", timeout=5)
            return True
        except Exception:
            time.sleep(5)
    return False


def run(cmd: list[str]) -> None:
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True, help="name=path,name=path,...")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--dtype", default="half")
    ap.add_argument("--gpu_mem", default="0.85")
    ap.add_argument("--max_model_len", default="4096")
    ap.add_argument("--evals", default="toolcall,e2e,latency")
    ap.add_argument("--limit", type=int, default=None, help="only N examples per eval (quick smoke test)")
    ap.add_argument("--startup_timeout", type=int, default=900)
    a = ap.parse_args()

    RESULTS.mkdir(parents=True, exist_ok=True)
    base_url = f"http://localhost:{a.port}/v1"
    evals = a.evals.split(",")
    for spec in a.models.split(","):
        name, path = spec.split("=", 1)
        log_path = RESULTS / f"vllm_{name}.log"
        print(f"\n=== {name}: serving {path} (log: {log_path})", flush=True)
        with log_path.open("w") as log:
            proc = subprocess.Popen(
                ["vllm", "serve", path, "--served-model-name", name, "--dtype", a.dtype,
                 "--max-model-len", a.max_model_len, "--gpu-memory-utilization", a.gpu_mem,
                 "--port", str(a.port)],
                stdout=log, stderr=subprocess.STDOUT,
            )
        try:
            if not wait_ready(a.port, proc, a.startup_timeout):
                print(f"vLLM failed to start for {name}. Last log lines:")
                print("".join(log_path.read_text(errors="ignore").splitlines(keepends=True)[-40:]))
                sys.exit(1)
            common = ["--base_url", base_url, "--model", name, "--name", name]
            lim = ["--limit", str(a.limit)] if a.limit else []
            if "toolcall" in evals:
                run([sys.executable, "-m", "evaluation.eval_toolcall", *common, *lim])
            if "e2e" in evals:
                run([sys.executable, "-m", "evaluation.eval_e2e", *common, *lim])
            if "latency" in evals:
                run([sys.executable, "-m", "evaluation.bench_latency", *common, "--concurrency", "1,4,8"])
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                proc.kill()
            time.sleep(5)  # let the GPU memory free up before the next server


if __name__ == "__main__":
    main()
