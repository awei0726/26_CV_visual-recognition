"""Local-only TF4 demo. Run from the repository root with Python 3.11."""

# ruff: noqa: E402 - load repository modules when run as a script.

import argparse
import asyncio
import json
import logging
import os
import struct
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from aiohttp import WSMsgType, web
from mediapipe.python.solutions.face_mesh import FaceMesh

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ASSETS = ROOT / "output/live-assets"
sys.path.insert(0, str(ROOT))

from live_demo.adapt import MIN_SHOTS, Personal, optimize_cpu
from live_demo.capture import POST_ROLL_MS, Endpoint, sample_clip, track_with_quality
from student.tf4 import StudentCTripleKD
from student.tf4_utils import GridCorrector, build_slot_vocab, edit_distance, read_jsonl

LOG = logging.getLogger(__name__)
PREVIEW = 0xFFFFFFFF
FILES = {
    "/sample.mp4": ASSETS / "sample.mp4",
    "/poster.jpg": ASSETS / "poster.jpg",
    "/demo.js": HERE / "demo.js",
    "/demo.css": HERE / "demo.css",
    "/fonts/inter-latin-400-normal.woff2": HERE / "fonts/inter-latin-400-normal.woff2",
    "/fonts/inter-latin-700-normal.woff2": HERE / "fonts/inter-latin-700-normal.woff2",
}
DEFAULT_THREADS = min(6, os.cpu_count() or 1)


def load_model(threads=DEFAULT_THREADS):
    cv2.setNumThreads(1)
    torch.set_num_threads(threads)
    net = StudentCTripleKD()
    state = torch.load(
        ROOT / "models/tf4/final.pt", map_location="cpu", weights_only=True
    )
    net.load_state_dict(state["model"])
    slots = build_slot_vocab(read_jsonl(ROOT / "data/tf4/grid_train.jsonl"))[0]
    return optimize_cpu(net), slots


class Session:
    """A single socket owns all camera state, the replay buffer and the score log."""

    def __init__(self, model, slots, trainer=None, *, enable_adabn=True):
        self._model = model
        self.slots = slots
        self.person = Personal(
            model, GridCorrector(slots), trainer, enable_adabn=enable_adabn
        )
        self.records = []
        self.endpoint = Endpoint()
        self.mode = "guided"
        self.frames = None
        self.duration = 3000
        self.post_roll = POST_ROLL_MS
        self.retry = False
        self.last_ms = -1
        self.sequence = 0

    def summary(self):
        self.person.poll()
        count = len(self.records)
        total_words = sum(row["words"] for row in self.records)
        base_errors = sum(row["base_errors"] for row in self.records)
        fewshot_errors = sum(row["errors"] for row in self.records)
        if total_words > 0:
            base_wer = round(base_errors * 100.0 / total_words, 4)
            fewshot_wer = round(fewshot_errors * 100.0 / total_words, 4)
            delta_wer = round(fewshot_wer - base_wer, 4)
        else:
            base_wer = fewshot_wer = delta_wer = None
        return dict(
            count=count,
            total_words=total_words,
            base_errors=base_errors,
            fewshot_errors=fewshot_errors,
            base_wer=base_wer,
            fewshot_wer=fewshot_wer,
            delta_wer=delta_wer,
            adapted=self.person.is_adapted,
            shots=self.person.shots,
            adapt_state=self.person.state,
            min_shots=MIN_SHOTS,
        )

    def select(self, mode, sequence):
        if mode not in ("guided", "free", "sample"):
            raise ValueError("Invalid mode")
        self.mode, self.sequence = mode, sequence
        self.person.discard()
        self.frames = None
        self.retry = False
        self.endpoint.clear()
        self.last_ms = -1

    def start(self, duration, post_roll=POST_ROLL_MS):
        if (
            self.mode != "guided"
            or self.frames is not None
            or self.person.pending is not None
        ):
            raise ValueError("Cannot start recording")
        if duration not in (3000, 3600):
            raise ValueError("Invalid duration")
        if not isinstance(post_roll, int) or not 0 <= post_roll <= POST_ROLL_MS:
            raise ValueError("Invalid post_roll")
        self.frames = []
        self.duration = duration
        self.post_roll = post_roll
        self.last_ms = -1
        self.retry = False

    def add(self, obs, ms):
        if ms == PREVIEW or ms <= self.last_ms:
            return None
        self.last_ms = ms
        if self.mode != "guided":
            return self.endpoint.step(obs, ms)
        if obs is not None and self.frames is not None and ms < self.duration + self.post_roll:
            if len(self.frames) < 160:
                self.frames.append(obs)
        return None

    def recognize(self, frames):
        t0 = time.perf_counter()
        guided = self.mode == "guided"
        clip, hint = sample_clip(frames, self.duration, free=not guided)
        if clip is None:
            self.retry = guided
            return dict(type="retry", message=hint)
        # Demo playback uses the frozen base network and cannot touch a user's record.
        if self.mode == "sample":
            sample_person = Personal(
                self._model, self.person.grammar, enable_adabn=False
            )
            pred = sample_person.predict_pair(clip.roi, trainable=False, guided=False)
            adapted = False
        else:
            pred = self.person.predict_pair(
                clip.roi, trainable=clip.trainable, guided=guided
            )
            adapted = pred.adapted
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return dict(
            type="result",
            text=pred.text,
            base_text=pred.base,
            adapted=adapted,
            shots=self.person.shots,
            adapt_state=self.person.state,
            latency_ms=latency_ms,
        )

    def confirm(self, label, missed=False):
        words = label.split(" ")
        if (
            self.mode != "guided"
            or len(words) != len(self.slots)
            or not all(w in s for w, s in zip(words, self.slots))
            or any(row["reference"] == label for row in self.records)
        ):
            raise ValueError("Invalid prompt")
        if missed:
            if not self.retry:
                raise ValueError("No missing result")
            text = ""
            base_text = ""
            errors = len(words)
            base_errors = len(words)
            adapted = self.person.is_adapted
        else:
            if self.person.pending is None:
                raise ValueError("No pending prediction")
            pend = self.person.pending
            text = pend.text
            base_text = pend.base
            adapted = pend.adapted
            errors = edit_distance(words, text.split())
            base_errors = edit_distance(words, base_text.split())
            self.person.learn(label)
        self.retry = False
        row = dict(
            reference=label,
            text=text,
            errors=errors,
            base_text=base_text,
            base_errors=base_errors,
            words=len(words),
            adapted=bool(adapted),
            missed=bool(missed),
        )
        self.records.append(row)
        return row

    def undo(self):
        if (
            self.frames is not None
            or self.person.pending is not None
            or not self.records
        ):
            raise ValueError("Cannot undo now")
        row = self.records.pop()
        if not row["missed"] and row["text"]:
            self.person.forget(row["reference"])
        self.person.base_errors_total = sum(
            r["base_errors"] for r in self.records if not r["missed"]
        )
        self.person.base_words_total = sum(
            r["words"] for r in self.records if not r["missed"]
        )

    def clear(self):
        self.select("guided", self.sequence)
        self.records.clear()
        self.person.cancel()


class Demo:
    def __init__(self, model, slots):
        self.model, self.slots = model, slots
        self.inference = ThreadPoolExecutor(1, thread_name_prefix="recognize")
        self.trainer = ThreadPoolExecutor(1, thread_name_prefix="update")

    async def startup(self, app):
        person = Personal(self.model, GridCorrector(self.slots), enable_adabn=False)
        await asyncio.get_running_loop().run_in_executor(
            self.inference,
            lambda: person.predict(
                np.zeros((75, 88, 88), np.uint8), trainable=False, guided=False
            ),
        )

    async def cleanup(self, app):
        for pool in (self.inference, self.trainer):
            pool.shutdown(cancel_futures=True)

    async def socket(self, request):
        if request.headers.get("Origin") != "http://" + request.host:
            raise web.HTTPForbidden()
        ws = web.WebSocketResponse(max_msg_size=524288, heartbeat=25)
        await ws.prepare(request)
        loop = asyncio.get_running_loop()
        session = Session(self.model, self.slots, self.trainer)

        async def send(**payload):
            await ws.send_json(dict(seq=session.sequence, **payload))

        async def recognize(frames):
            try:
                result = await loop.run_in_executor(
                    self.inference, session.recognize, frames
                )
            except Exception:
                LOG.exception("Recognition failed")
                session.person.discard()
                result = dict(type="retry", message="这次未能完成识别，请重试")
                session.retry = session.mode == "guided"
            await send(**result)

        try:
            with FaceMesh(
                min_detection_confidence=0.4, min_tracking_confidence=0.4
            ) as mesh:
                await send(type="ready", slots=self.slots, summary=session.summary())
                async for message in ws:
                    if message.type == WSMsgType.BINARY:
                        if len(message.data) < 5:
                            raise ValueError("Empty frame")
                        ms = struct.unpack_from("<I", message.data)[0]
                        obs, hint, quality = await asyncio.to_thread(
                            track_with_quality, mesh, message.data[4:], ms
                        )
                        frames = session.add(obs, ms)
                        if session.person.poll():
                            await send(type="adapt", summary=session.summary())
                        await send(
                            type="frame",
                            face=obs is not None,
                            hint=hint,
                            speaking=session.endpoint.start is not None,
                            quality=quality,
                        )
                        if frames:
                            await recognize(frames)
                        continue
                    if message.type != WSMsgType.TEXT:
                        break
                    data = json.loads(message.data)
                    if not isinstance(data, dict) or type(data.get("seq")) is not int:
                        raise ValueError("Invalid message")
                    op = data["op"]
                    if op == "mode":
                        session.select(data["mode"], data["seq"])
                    elif data["seq"] != session.sequence:
                        continue
                    elif op == "begin":
                        session.start(
                            data["duration"], data.get("post_roll", POST_ROLL_MS)
                        )
                    elif op == "end" and session.frames is not None:
                        frames, session.frames = session.frames, None
                        await recognize(frames)
                    elif op == "flush" and session.mode == "sample":
                        if session.endpoint.start is not None:
                            await recognize(list(session.endpoint.frames))
                        session.endpoint.clear()
                        await send(type="finished")
                    elif op in ("accept", "miss"):
                        row = session.confirm(data["label"], missed=op == "miss")
                        await send(
                            type="accepted", row=row, summary=session.summary()
                        )
                    elif op == "undo":
                        session.undo()
                        await send(type="undone", summary=session.summary())
                    elif op == "reset":
                        session.clear()
                        await send(type="cleared", summary=session.summary())
                    else:
                        raise ValueError("Invalid action")
        except (KeyError, ValueError, TypeError):
            await ws.close(code=1008, message=b"Invalid session action")
        except ConnectionResetError:
            pass
        finally:
            session.clear()
        return ws


async def asset(req):
    if req.path in ("/", "/ktv"):
        page = (HERE / "index.html").read_text(encoding="utf-8")
        if not (ASSETS / "sample.mp4").is_file():
            page = page.replace('data-sample="yes"', 'data-sample="no"')
        if not all(FILES[k].is_file() for k in ("/sample.mp4", "/poster.jpg")):
            page = page.replace('<img src="/poster.jpg" alt="">', "")
        return web.Response(text=page, content_type="text/html")
    path = FILES[req.path]
    if not path.is_file():
        raise web.HTTPNotFound()
    return web.FileResponse(path)


def create_app(port=8765, threads=DEFAULT_THREADS):
    @web.middleware
    async def local(req, handler):
        if req.host not in (f"127.0.0.1:{port}", f"localhost:{port}"):
            raise web.HTTPForbidden()
        response = await handler(req)
        if not response.prepared:
            response.headers.update(
                {
                    "Cache-Control": "no-store",
                    "Permissions-Policy": "camera=(self), microphone=()",
                    "X-Frame-Options": "DENY",
                    "X-Content-Type-Options": "nosniff",
                }
            )
        return response

    app = web.Application(middlewares=[local])
    demo = Demo(*load_model(threads))
    app.on_startup.append(demo.startup)
    app.on_cleanup.append(demo.cleanup)
    for path in ("/", "/ktv", *FILES):
        app.router.add_get(path, asset)
    app.router.add_get("/guided", demo.socket)
    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--threads", type=int, default=DEFAULT_THREADS)
    args = parser.parse_args()
    if not 1 <= args.threads <= 64 or not 1 <= args.port <= 65535:
        parser.error("Use 1 to 64 CPU threads and a valid port")
    web.run_app(
        create_app(args.port, args.threads),
        host="127.0.0.1",
        port=args.port,
        access_log=None,
    )
