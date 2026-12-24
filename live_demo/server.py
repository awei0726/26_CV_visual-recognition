import argparse, asyncio, base64, sys, time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2, numpy as np, torch
from aiohttp import web, WSMsgType
from mediapipe.python.solutions.face_mesh import FaceMesh

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ASSETS = ROOT / "output/live-assets"
sys.path.insert(0, str(ROOT))
from student.tf4 import StudentCTripleKD
from student.student_d import normalize_per_clip, greedy_decode_batch
from student.tf4_utils import GridCorrector, build_slot_vocab, read_jsonl
from student.roi88 import FM_ALL28_IDX, MEAN_FACE_PATH, IBUG_STABLE_IDX, cut_patch_safe

cv2.setNumThreads(1)
torch.set_num_threads(4)
net = StudentCTripleKD().eval()
net.load_state_dict(
    torch.load(ROOT / "models/tf4/final.pt", map_location="cpu", weights_only=True)[
        "model"
    ]
)
grammar = GridCorrector(
    build_slot_vocab(read_jsonl(ROOT / "data/tf4/grid_train.jsonl"))[0]
)
reference = np.load(MEAN_FACE_PATH)[list(IBUG_STABLE_IDX)].astype("f")
worker = ThreadPoolExecutor(1)


@torch.inference_mode()
def infer(arr, mode):
    start = time.perf_counter()
    v = torch.from_numpy(arr)[None, :, None].float() / 255
    mask = torch.ones(1, len(arr), dtype=torch.bool)
    h = net.encoder.encode(normalize_per_clip(v, mask), mask)
    if mode == "ctc":
        text = grammar.decode(net.encoder.ctc_head(h)[0].numpy())
    else:
        text = greedy_decode_batch(net.decoder, net.decoder.project_memory(h), ~mask)[0]
    return text, round((time.perf_counter() - start) * 1000)


class Stream:
    def __init__(self):
        self.frames = deque(maxlen=75)
        self.motion = deque(maxlen=4)
        self.votes = deque(maxlen=5)
        self.points = deque(maxlen=7)
        self.start = self.last = None
        self.pending = None
        self.n = 0
        self.prev = None
        self.missing = 0
        self.epoch = 0

    def track(self, mesh, data):
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return None
        h, w = img.shape[:2]
        faces = mesh.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).multi_face_landmarks
        if not faces:
            return None
        lm = faces[0].landmark

        def pt(i):
            return np.array([lm[i].x * w, lm[i].y * h], dtype="f")

        def dist(i, j):
            return float(np.linalg.norm(pt(i) - pt(j)))

        pts = np.array([pt(i) for i in FM_ALL28_IDX])
        eye = dist(33, 263)
        if eye < 24:
            return None
        self.points.append(pts)
        # Causal smoothing, aligned to current face position.
        avg = np.mean(self.points, axis=0)
        avg += pts.mean(0) - avg.mean(0)
        M = cv2.estimateAffinePartial2D(avg[:8], reference, method=cv2.LMEDS)[0]
        if M is None:
            return None
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        warp = cv2.warpAffine(gray, M, (256, 256), borderMode=cv2.BORDER_CONSTANT)
        roi = cut_patch_safe(warp, avg[8:] @ M[:, :2].T + M[:, 2])[4:92, 4:92].copy()
        shape = np.array([dist(13, 14), dist(61, 291), dist(0, 17), dist(82, 87)]) / eye
        box = cv2.boundingRect(pts[8:])
        return roi, shape, [a / b for a, b in zip(box, [w, h, w, h])]

    def step(self, obs):
        if obs is None:
            self.missing += 1
            if self.missing == 5:
                old = self.epoch
                self.__init__()
                self.epoch = old + 1
            return {"state": "未检测到正脸", "face": False}, False
        self.missing = 0
        roi, shape, box = obs
        self.frames.append(roi)
        self.motion.append(shape)
        self.n += 1
        n = self.n
        score = (
            float(max(np.ptp(self.motion, axis=0) * [1, 0.65, 0.8, 1]))
            if len(self.motion) == 4
            else 0
        )
        active = score >= 0.014
        self.votes.append(active)
        if self.start is None and sum(self.votes) >= 3:
            self.start = n - 3
            self.last = n
        if self.start is not None:
            if active:
                self.last = n
            if n - self.last >= 9:
                if self.last - self.start >= 21:
                    self.pending = n + (-n % 5)
                self.start = None
                self.votes.clear()
        state = "确认中" if self.pending else "说话中" if self.start else "等待说话"
        msg = dict(
            face=True,
            state=state,
            score=score,
            box=box,
            n=n,
            roi=base64.b64encode(cv2.imencode(".jpg", roi)[1]).decode(),
        )
        return msg, n % 5 == 0 and n >= 25 and (
            self.start is not None or self.pending is not None
        )

    def accept(self, t, text, ms):
        stable = bool(self.prev and 0 < t - self.prev[0] <= 10 and self.prev[1] == text)
        self.prev = (t, text)
        msg = dict(text=text, ms=ms, stable=stable)
        if self.pending and t >= self.pending:
            if stable and t <= self.pending + 15:
                msg["final"] = True
                self.pending = None
            elif t >= self.pending + 15:
                msg["reject"] = True
                self.pending = None
        return msg


async def socket(req):
    if req.headers.get("Origin") != "http://" + req.host:
        raise web.HTTPForbidden()
    ws = web.WebSocketResponse(max_msg_size=524288)
    await ws.prepare(req)
    loop = asyncio.get_running_loop()
    mode = "att" if req.query.get("mode") == "att" else "ctc"
    stream = Stream()
    queue = asyncio.Queue(maxsize=1)
    mesh = FaceMesh(min_detection_confidence=0.4, min_tracking_confidence=0.4)

    async def predict(epoch, t, frames):
        try:
            text, ms = await loop.run_in_executor(worker, infer, frames, mode)
            if epoch == stream.epoch and not ws.closed:
                await ws.send_json(stream.accept(t, text, ms))
        except Exception:
            if not ws.closed:
                await ws.send_json({"error": "推理失败，请重新启动识别"})

    async def consume():
        while True:
            await predict(*(await queue.get()))

    task = asyncio.create_task(consume())
    try:
        await ws.send_json({"ready": True})
        async for m in ws:
            if m.type != WSMsgType.BINARY:
                break
            obs = await asyncio.to_thread(stream.track, mesh, m.data)
            result, run = stream.step(obs)
            await ws.send_json(result)
            if run:
                if queue.full():
                    queue.get_nowait()
                queue.put_nowait((stream.epoch, stream.n, np.stack(stream.frames)))
    finally:
        if task:
            task.cancel()
        mesh.close()
    return ws


@web.middleware
async def local(req, handler):
    if req.host not in (f"127.0.0.1:{port}", f"localhost:{port}"):
        raise web.HTTPForbidden()
    return await handler(req)


app = web.Application(middlewares=[local])


async def asset(req):
    if req.path == "/":
        page = (HERE / "index.html").read_text(encoding="utf-8")
        if not (ASSETS / "sample.mp4").is_file():
            page = page.replace('poster="/poster.jpg"', "").replace(
                'data-sample="yes"', 'data-sample="no"'
            )
        return web.Response(
            text=page, content_type="text/html", headers={"Cache-Control": "no-store"}
        )
    return web.FileResponse(
        {
            "/sample.mp4": ASSETS / "sample.mp4",
            "/poster.jpg": ASSETS / "poster.jpg",
        }[req.path]
    )


for path in ["/", "/sample.mp4", "/poster.jpg"]:
    app.router.add_get(path, asset)
app.router.add_get("/live", socket)


async def guided(req):
    if req.headers.get("Origin") != "http://" + req.host:
        raise web.HTTPForbidden()
    from adapt import Personal, sample_clip
    import struct

    loop = asyncio.get_running_loop()
    ws = web.WebSocketResponse(max_msg_size=524288)
    await ws.prepare(req)
    person = Personal(net, grammar)
    tracker = Stream()
    frames = None
    slots = build_slot_vocab(read_jsonl(ROOT / "data/tf4/grid_train.jsonl"))[0]
    with FaceMesh(min_detection_confidence=0.4, min_tracking_confidence=0.4) as mesh:
        await ws.send_json(dict(type="ready", slots=slots))
        async for m in ws:
            if m.type == WSMsgType.BINARY:
                if len(m.data) < 5:
                    break
                timestamp = struct.unpack("<I", m.data[:4])[0]
                obs = await asyncio.to_thread(tracker.track, mesh, m.data[4:])
                if (
                    obs is not None
                    and frames is not None
                    and timestamp < 3000
                    and len(frames) < 100
                ):
                    frames.append((timestamp, obs[0], obs[1]))
                await ws.send_json(dict(type="frame", box=obs[2] if obs else None))
            elif m.type == WSMsgType.TEXT:
                if m.data == "begin" and frames is None and person.pending is None:
                    frames = []
                elif m.data == "end" and frames is not None:
                    arr, err = sample_clip(frames)
                    frames = None
                    if err:
                        await ws.send_json(dict(type="retry", message=err))
                    else:
                        start = time.perf_counter()
                        result = await loop.run_in_executor(worker, person.predict, arr)
                        await ws.send_json(
                            dict(
                                type="result",
                                **result,
                                ms=round((time.perf_counter() - start) * 1000),
                            )
                        )
                elif m.data == "discard":
                    person.pending = None
                    frames = None
                    await ws.send_json(dict(type="discarded"))
                elif m.data.startswith("accept ") and person.pending is not None:
                    label = m.data[7:]
                    words = label.split(" ")
                    if (
                        len(words) != 6
                        or not all(w in s for w, s in zip(words, slots))
                        or label in person.seen
                    ):
                        break
                    start = time.perf_counter()
                    await loop.run_in_executor(worker, person.learn, label)
                    await ws.send_json(
                        dict(
                            type="accepted",
                            shots=person.shots,
                            count=len(person.samples),
                            ms=round((time.perf_counter() - start) * 1000),
                        )
                    )
                else:
                    break
            else:
                break
    return ws


async def karaoke_page(req):
    return web.FileResponse(HERE / "ktv.html", headers={"Cache-Control": "no-store"})


app.router.add_get("/ktv", karaoke_page)
app.router.add_get("/guided", guided)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8765)
    port = parser.parse_args().port
    worker.submit(infer, np.zeros((75, 88, 88), np.uint8), "ctc").result()
    worker.submit(infer, np.zeros((75, 88, 88), np.uint8), "att").result()
    web.run_app(app, host="127.0.0.1", port=port, access_log=None)
