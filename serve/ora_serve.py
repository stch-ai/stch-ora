"""Serve one Ora checkpoint (LeRobot PR #5763's `ora` policy) over a small HTTP protocol, so a
simulator client (our ClothDojo twin of a two-Piper station, see sim/README.md) drives it as it drives our π0.5 server.

usage (on the GPU VM, in the LeRobot checkout's venv):
  HF_HOME=$ORA/hf .venv/bin/python ora_serve.py <pretrained_model or LoRA adapter folder> --dataset <training dataset folder> [--port 8806]

GET /info and POST /chunk (protocol in sim/README.md): three JPEGs and 14 numbers in, a chunk of actions out (5 steps of 14
joints, absolute, in the recording's units).

Ora is not a chunk-in, chunk-out model like π0.5. It keeps one conversation for a whole episode, and the released
contract predicts frames t+5 to t+9 from the observation at t, so that the next prediction runs while a chunk plays.
This server does both:
- One conversation per trial. A request with "reset" (the twin's first call) starts a new one; each keep-alive
  connection keeps its own, so several trials can share the one model.
- One chunk of lag. A call at frame t returns the chunk predicted at t-5 for frames t..t+4, and predicts the chunk
  for t+5..t+9 from what it sees now. The first call of a trial predicts twice from the same frame, as the policy's
  own select_action does. So Ora acts 5 frames (167 ms) behind what it sees, against the 4 steps the other models
  were run with (--latency-steps 4).
Run the twin with --exec 5 --latency-steps 0 --no-smooth: the lag is here, and a 5-step chunk is too short to smooth.

It listens on localhost only and is for a simulator, never the arms."""
import argparse
import hashlib
import json
import socket
import struct
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np
import torch

CAMS = ["observation.images.cam_high", "observation.images.cam_left_wrist", "observation.images.cam_right_wrist"]


def load(path, codec, dataset):
    """The policy and its processors from a LoRA checkpoint: the base the adapter names, the adapter merged in."""
    from pathlib import Path as P
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
    from lerobot.policies.factory import make_policy, make_pre_post_processors

    cfg = PreTrainedConfig.from_pretrained(path)
    if codec: cfg.action_codec = codec
    cfg.device, cfg.pretrained_path = "cuda", path
    cfg.use_peft = (P(path) / "adapter_config.json").exists()
    meta = LeRobotDatasetMetadata("local/" + P(dataset).name, root=dataset)   # the features and stats it trained on
    policy = make_policy(cfg, ds_meta=meta)
    if hasattr(policy, "merge_and_unload"): policy = policy.merge_and_unload()   # plain OraPolicy, LoRA folded in
    policy.eval()
    pre, post = make_pre_post_processors(cfg, pretrained_path=path)
    return policy, pre, post, cfg


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint")
    ap.add_argument("--port", type=int, default=8806)
    ap.add_argument("--codec", help="the action codec (Hub id or folder), when the checkpoint is an adapter saved elsewhere")
    ap.add_argument("--prompt", help="send this task whatever the caller sends (default: the caller's)")
    ap.add_argument("--dataset", required=True, help="the training dataset's folder (its features and stats)")
    a = ap.parse_args()
    t0 = time.perf_counter()
    policy, pre, post, cfg = load(a.checkpoint, a.codec, a.dataset)
    lag = cfg.action_start_offset // cfg.chunk_size
    lock = threading.Lock()
    name = "/".join(Path(a.checkpoint).resolve().parts[-3:])
    fp = hashlib.sha256(name.encode()).hexdigest()[:16]
    info = {"fingerprint": fp, "checkpoint": name, "gpu": torch.cuda.get_device_name(0), "cam_keys": CAMS,
            "chunk": cfg.chunk_size, "steps": 0, "lag_chunks": lag, "host": socket.gethostname(),
            "load_s": round(time.perf_counter() - t0, 1)}

    def predict(session, jpegs, state, task):
        """One chunk (chunk_size, 14), absolute, from this observation, in this trial's conversation."""
        obs = {k: torch.from_numpy(cv2.cvtColor(cv2.imdecode(np.frombuffer(j, np.uint8), cv2.IMREAD_COLOR),
                                                cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float()[None] / 255.0
               for k, j in zip(CAMS, jpegs)}
        obs["observation.state"] = torch.tensor(state, dtype=torch.float32)[None]
        obs["task"] = [task]
        with lock, torch.no_grad():
            policy._sessions = [session] if session is not None else []
            batch = pre(obs)
            chunk = policy.predict_action_chunk(batch)          # (1, chunk, 14), relative to the state
            chunk = post(chunk)                                  # absolute, anchored on the state just seen
            return policy._sessions[0], np.asarray(chunk.float().cpu())[0]

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def setup(self):
            super().setup()
            self.request.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self.session, self.ahead = None, []

        def _send(self, code, obj):
            body = json.dumps(obj).encode()
            self.wfile.write((f"HTTP/1.1 {code} {self.responses.get(code, ('',))[0]}\r\nContent-Type: application/json\r\n"
                              f"Content-Length: {len(body)}\r\n\r\n").encode() + body)

        def do_GET(self):
            self._send(200, info) if self.path == "/info" else self._send(404, {"error": f"no {self.path}"})

        def do_POST(self):
            if self.path != "/chunk": return self._send(404, {"error": f"no {self.path}"})
            try:
                body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                n = struct.unpack(">I", body[:4])[0]
                header, at, jpegs = json.loads(body[4:4 + n]), 4 + n, {}
                for key, size in header["images"]:
                    jpegs[key], at = body[at:at + size], at + size
                if header.get("reset"): self.session, self.ahead = None, []
                task = a.prompt or header["task"]
                t = time.perf_counter()
                while len(self.ahead) <= lag:   # the first call fills the lag from the same frame
                    self.session, chunk = predict(self.session, [jpegs[k] for k in CAMS], header["state"], task)
                    self.ahead.append(chunk)
                self._send(200, {"chunk": self.ahead.pop(0).tolist(), "infer_ms": round((time.perf_counter() - t) * 1000)})
            except Exception as e:   # noqa: BLE001 - the caller shows the error
                traceback.print_exc()
                self._send(500, {"error": f"{type(e).__name__}: {e}"})

        def log_message(self, fmt, *args):
            pass

    print(f"loaded {name} in {info['load_s']} s (lag {lag} chunk); serving on localhost:{a.port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
