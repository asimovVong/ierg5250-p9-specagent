"""Record the live demo as a 2560x1440 video, rendered from the real terminal output.

The demo runs for real (same command as on stage); every chunk it prints is captured with its wall-clock
offset, and frames are drawn from that log at real speed (a terminal-style renderer: '\\r' rewrites the line,
'\\n' starts a new one). A title card goes first and the timeline figure the run produced goes last. Rendering from
the captured output (rather than screen capture) keeps the text sharp at any resolution and records nothing
else on the screen.

  record_demo.py --task hard-21 --size XL --out-dir <dir>
"""
import argparse
import codecs
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

W, H, FPS = 2560, 1440, 20
BG, FG, DIM, ACCENT = (13, 17, 23), (230, 237, 243), (139, 148, 158), (27, 175, 122)
FONT = "/System/Library/Fonts/Menlo.ttc"
SANS = "/System/Library/Fonts/SFNS.ttf"  # cards are English; system font present on every macOS


def capture(cmd, env, log_path):
    t0 = time.perf_counter()
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=dict(env, PYTHONIOENCODING="utf-8"),
                         bufsize=0)
    dec = codecs.getincrementaldecoder("utf-8")("replace")  # multi-byte characters may straddle reads
    events = []
    while True:
        b = p.stdout.read(256)
        if not b:
            break
        text = dec.decode(b)
        if text:
            events.append((time.perf_counter() - t0, text))
    p.wait()
    log_path.write_text(json.dumps({"cmd": cmd, "events": events, "returncode": p.returncode}, ensure_ascii=False))
    return events, p.returncode


def screen_at(events, t):
    lines, cur = [""], ""
    for ts, chunk in events:
        if ts > t:
            break
        for ch in chunk:
            if ch == "\n":
                lines[-1] = cur
                lines.append("")
                cur = ""
            elif ch == "\r":
                cur = ""
            else:
                cur += ch
        lines[-1] = cur
    return lines


def card(title, subtitle_lines, font_big, font_mid):
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.text((160, 420), title, font=font_big, fill=FG)
    y = 560
    for s, color in subtitle_lines:
        d.text((160, y), s, font=font_mid, fill=color)
        y += 78
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="hard-21")
    ap.add_argument("--size", default="XL")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--name", default="9_demo_B0_vs_B2")
    ap.add_argument("--from-log", action="store_true", help="re-render from the saved terminal log instead of re-running")
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    here = Path(__file__).resolve().parent
    cmd = [sys.executable, "-u", str(here / "demo.py"), "--task", a.task, "--size", a.size, "--out-dir", str(out)]
    log = out / f"{a.name}_terminal_log.json"
    if a.from_log:
        saved = json.loads(log.read_text())
        events, rc = [tuple(e) for e in saved["events"]], saved["returncode"]
    else:
        events, rc = capture(cmd, dict(os.environ), log)
    if rc != 0:
        raise SystemExit(f"demo failed with code {rc}; see the terminal log")

    mono = ImageFont.truetype(FONT, 34)
    big = ImageFont.truetype(SANS, 84)
    mid = ImageFont.truetype(SANS, 46)
    frames = out / "_frames"
    frames.mkdir(exist_ok=True)
    for f in frames.glob("*.png"):
        f.unlink()
    n = 0

    def put(img, count):
        nonlocal n
        for _ in range(count):
            img.save(frames / f"{n:05d}.png")
            n += 1

    put(card("When is speculation worth it?  ·  Live demo",
             [("Same task, same local model (Qwen3-8B on a 24 GB MacBook Air).", FG),
              ("B0: no speculation.   B2: rule-based speculation + benefit check, behind the privacy gate.", FG),
              (f"Task {a.task} on the 8M-row sales table. Real run, real timings.", DIM)], big, mid), FPS * 5)

    end = events[-1][0] + 1.5
    line_h, x0, y0 = 46, 90, 70
    t, last_key = 0.0, None
    while t <= end:
        lines = screen_at(events, t)[-28:]
        key = "\n".join(lines)
        if key != last_key:  # cache the text only; the clock is drawn fresh on a copy for every frame
            base = Image.new("RGB", (W, H), BG)
            d = ImageDraw.Draw(base)
            for i, ln in enumerate(lines):
                color = ACCENT if ("saved" in ln or "done in" in ln) else (DIM if ln.startswith("timeline figure") else FG)
                d.text((x0, y0 + i * line_h), ln, font=mono, fill=color)
            last_key, cached = key, base
        img = cached.copy()
        ImageDraw.Draw(img).text((W - 520, H - 70), f"t = {t:5.1f} s (real time)", font=mono, fill=DIM)
        put(img, 1)
        t += 1 / FPS

    fig = next(out.glob(f"timeline_{a.task}_{a.size}_live.png"), None)
    if fig:
        img = Image.new("RGB", (W, H), (255, 255, 255))
        im = Image.open(fig).convert("RGB")
        im.thumbnail((W - 200, H - 200))
        img.paste(im, ((W - im.width) // 2, (H - im.height) // 2))
        put(img, FPS * 7)

    video = out / f"{a.name}.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", str(frames / "%05d.png"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart", str(video)],
                   check=True)
    for f in frames.glob("*.png"):
        f.unlink()
    frames.rmdir()
    print("video ->", video)


if __name__ == "__main__":
    main()
