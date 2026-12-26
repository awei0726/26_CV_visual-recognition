"""UI integration checks using a local sample and a simulated camera, never a webcam."""

import argparse
import csv
import io
import json
from pathlib import Path

from playwright.sync_api import sync_playwright

# A static video frame is used for preview. Only start moving when the prompt starts.
CAMERA = """
window.simulateSpeech = true;
Object.defineProperty(navigator.mediaDevices, 'getUserMedia', {value: async opts => {
  if (opts.audio !== false) throw Error("Unexpected microphone request");
  if (window.denyCamera)
    throw new DOMException("declined", "NotAllowedError");
  const source = document.createElement("video");
  source.muted = source.playsInline = true;
  source.src = "/sample.mp4";
  await new Promise((ok, fail) => {source.onloadeddata = ok; source.onerror = fail});
  const stage = document.createElement("canvas");
  stage.width = source.videoWidth;
  stage.height = source.videoHeight;
  const ctx = stage.getContext("2d");
  const media = stage.captureStream(0);
  const observer = new MutationObserver(() => {
    if (!document.getElementById("timeline").hidden && window.simulateSpeech) {
      source.currentTime = 1.2;
      source.playbackRate = 3000 / Number(document.getElementById("tempo").value);
      source.play();
    } else {
      source.pause();
      source.currentTime = 0;
    }
  });
  observer.observe(document.getElementById("timeline"), {attributes:true, attributeFilter:["hidden"]});
  const timer = setInterval(() => {
    if (!media.active) {
      clearInterval(timer); observer.disconnect(); source.pause(); return;
    }
    ctx.drawImage(source, 0, 0);
    ctx.fillStyle = Math.random() > 0.5 ? "#111" : "#222";
    ctx.fillRect(0, 0, 1, 1);
    media.getVideoTracks()[0].requestFrame();
  }, 40);
  ctx.drawImage(source, 0, 0);
  window.cameraStream = media;
  window.playFree = () => {source.currentTime = 0; source.play()};
  return media;
}});
"""


def check(app, url, expected, screenshots):
    page = app.new_page(viewport={"width": 1366, "height": 768})
    page.add_init_script(CAMERA)
    page.set_default_timeout(15000)
    errors, sent, received = [], [], []

    def record(socket):
        def collect(data, target):
            if isinstance(data, str):
                target.append(json.loads(data))

        socket.on("framesent", lambda m: collect(m, sent))
        socket.on("framereceived", lambda m: collect(m, received))

    page.on("websocket", record)
    page.on("pageerror", lambda exc: errors.append(str(exc)))

    def wait(phase):
        page.wait_for_function("value => phase === value && !saving", arg=phase)

    def snap(name):
        if screenshots:
            screenshots.mkdir(exist_ok=True, parents=True)
            page.screenshot(path=screenshots / (name + ".png"), full_page=True)

    page.goto(url.rstrip("/") + "/ktv")
    page.wait_for_selector("#prompt span")
    assert page.evaluate(
        "phrase.length === 6 && phrase.every((w,i) => slots[i].includes(w))"
    )
    # Requirement 1: Color webcam preview (no CSS grayscale filter on <video>).
    assert page.evaluate("getComputedStyle(document.getElementById('video')).filter === 'none'")

    # Requirement 2: Overall average WER (Base vs Few-Shot + delta), NO exact-match sentence count.
    assert page.inner_text("#baseWer") == "—"
    assert page.inner_text("#wer") == "—"
    assert page.inner_text("#werDelta") == "—"
    assert page.locator("#accuracy").count() == 0
    assert page.locator("#exactCount").count() == 0
    body_text = page.inner_text("body")
    assert "句全对" not in body_text and "整句准确率" not in body_text

    page.click("#shuffleBtn")
    assert page.inner_text("#count") == "0"
    page.evaluate("document.fonts.ready")
    assert page.evaluate("""() => {
        const fonts = Array.from(document.fonts).filter(f => f.family === "Inter");
        return fonts.length === 2 && fonts.every(f => f.status === "loaded")
            && fonts.map(f => f.weight).sort().join() === "400,700";
    }""")
    page.click("#helpBtn")
    assert page.locator("#guide").is_visible()
    page.click("#dismiss")
    snap("desktop")
    for width in (320, 390, 521, 768, 820, 821, 1024, 1440, 1920):
        page.set_viewport_size({"width": width, "height": 844})
        assert page.evaluate("""() => {
            const body = document.body.getBoundingClientRect();
            const grid = getComputedStyle(document.querySelector(".grid"));
            const track = (body.width + parseFloat(grid.columnGap)) / 12;
            const edges = ".identity, nav button, #helpBtn, .view, .panel, .words span, #primary, #stats .metrics .metric, #showHistory";
            return document.documentElement.scrollWidth <= innerWidth
                && grid.gridTemplateColumns.split(" ").length === 12
                && [...document.querySelectorAll(edges)].every(node => {
                    const x = (node.getBoundingClientRect().left - body.left) / track;
                    return Math.abs(x - Math.round(x)) * track < 0.75
                        && getComputedStyle(node).textAlign === "left";
                });
        }"""), f"Grid overflow or alignment error at {width}px"
        if width == 390:
            snap("mobile")
    page.set_viewport_size({"width": 1366, "height": 768})
    page.click("#freeTab")
    assert page.locator("#stats").is_hidden()
    assert page.locator("#slots h3").count() == 6
    page.click("#guidedTab")
    page.evaluate("window.denyCamera = true")
    page.click("#primary")
    page.wait_for_selector("#notice")
    assert page.inner_text("#count") == "0"
    page.evaluate("window.denyCamera = false")
    if page.locator("#example").is_visible():
        page.click("#example")
        wait("sampleDone")
        text = page.inner_text("#freePrediction")
        print("Example:", text)
        assert len(text.split()) == 6
        if expected:
            assert text == expected
        assert page.inner_text("#count") == "0"
        page.click("#primary")
        page.click("#primary")
        page.wait_for_selector("#primary:enabled")
        wait("preview")
        assert page.evaluate(
            "getComputedStyle(document.getElementById('video')).filter === 'none'"
        )
        assert page.locator("#readiness").is_visible()
        assert page.locator("#qPitch").is_visible()
        assert page.locator("#roiToggle").is_visible()
        page.click("#roiToggle")
        page.locator("#roiPreview").wait_for(state="visible")
        page.click("#roiToggle")
        page.locator("#roiPreview").wait_for(state="hidden")
        frame_msgs = [m for m in received if m["type"] == "frame"]
        assert frame_msgs and "quality" in frame_msgs[-1]
        assert {
            "ok", "issues", "brightness", "contrast", "sharpness",
            "yaw", "roll", "pitch", "face_scale", "eye_px", "mouth_box"
        }.issubset(
            frame_msgs[-1]["quality"]
        )
        page.click("#primary")
        wait("recording")
        assert page.locator("#cadence").is_visible()
        wait("feedback")
        predicted = page.inner_text("#prediction").strip()
        print("Guided:", predicted)
        assert len(predicted.split()) == 6
        assert page.locator("#baseCompare").is_visible()
        assert not any("label" in m for m in sent)
        result_msgs = [m for m in received if m["type"] == "result"]
        assert result_msgs
        assert {
            "type", "seq", "text", "base_text", "adapted", "shots", "adapt_state", "latency_ms"
        }.issubset(result_msgs[-1])
        ref = page.evaluate("phrase.join(' ')")
        wrong = sum(a != b for a, b in zip(ref.split(), predicted.split()))
        page.click("#primary")
        wait("preview")
        assert page.inner_text("#count") == "1"
        assert page.inner_text("#wer") == f"{wrong * 100 / 6:.2f}%"
        assert page.inner_text("#baseWer") == f"{wrong * 100 / 6:.2f}%"
        assert page.inner_text("#werDelta") == "0.00 pp"
        page.evaluate("window.simulateSpeech = false")
        page.select_option("#tempo", "3600")
        page.click("#primary")
        wait("retry")
        assert page.inner_text("#count") == "1"
        page.click("#secondary")
        wait("preview")
        expected_wer = f"{(wrong + 6) * 100 / 12:.2f}%"
        assert page.inner_text("#wer") == expected_wer
        assert page.inner_text("#baseWer") == expected_wer
        page.click("#showHistory")
        with page.expect_download() as download:
            page.click("#export")
        data = download.value.path().read_text(encoding="utf-8-sig")
        rows = list(csv.reader(io.StringIO(data)))
        assert len(rows) == 4 and rows[1][1] == ref and rows[2][3] == "6" and rows[2][5] == "6"
        assert rows[3][0] == "总体平均"
        page.click("#undo")
        page.wait_for_function("historyRows.length === 1 && !saving")
        assert page.inner_text("#wer") == f"{wrong * 100 / 6:.2f}%"
        assert page.inner_text("#baseWer") == f"{wrong * 100 / 6:.2f}%"
        page.evaluate("window.simulateSpeech = true")
        page.click("#primary")
        wait("feedback")
        page.click("#secondary")
        wait("preview")
        assert page.inner_text("#count") == "1"
        page.click(".automatic")
        page.click("#primary")
        wait("feedback")
        wait("count")
        assert page.inner_text("#count") == "2"
        page.click("#primary")
        wait("preview")
        page.click("#stopBtn")
        wait("off")
        assert not page.evaluate("window.cameraStream.active")
        page.click("#reset")
        page.click("#doClear")
        page.wait_for_function("!saving && historyRows.length === 0")
        assert page.inner_text("#wer") == "—"
        assert page.inner_text("#baseWer") == "—"
        assert page.inner_text("#werDelta") == "—"
        page.click("#freeTab")
        page.click("#primary")
        wait("free")
        page.evaluate("window.playFree()")
        page.wait_for_selector("#freePrediction:not(.placeholder)")
        print("Free:", page.inner_text("#freePrediction"))
        page.click("#primary")
        page.click("#guidedTab")
        assert page.inner_text("#count") == "0"
    else:
        assert not expected, "No sample.mp4"
        print("Optional video checks skipped (no sample.mp4).")
    assert not errors, errors
    page.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url", nargs="?", default="http://127.0.0.1:8765/")
    parser.add_argument(
        "channel", nargs="?", help="chrome, msedge or bundled Chromium if omitted"
    )
    parser.add_argument("--expect")
    parser.add_argument("--screenshots", type=Path)
    args = parser.parse_args()
    with sync_playwright() as p:
        browser = p.chromium.launch(
            channel=args.channel, args=["--deny-permission-prompts"]
        )
        check(browser, args.url, args.expect, args.screenshots)
        browser.close()
    print("Browser checks passed.")
