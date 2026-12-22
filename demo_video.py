"""Record the demo video: narrated cards plus a live, edited walk through the dashboard.

Needs the dashboard running (run.bat) and, once:
    .venv\\Scripts\\pip install playwright imageio-ffmpeg edge-tts && .venv\\Scripts\\python -m playwright install ffmpeg
Then:
    set PLANNER_PASSWORD=...   (the planner login the dashboard printed)
    .venv\\Scripts\\python demo_video.py
Writes build/demo/demo.mp4 (git-ignored: it shows the real data), demo.srt and narration.txt.
The voice is Microsoft's neural read-aloud voice (online: only the narration text below is sent).
To use your own voice, record narration.txt and swap the audio track.
"""
import asyncio
import json
import math
import os
import random
import re
import subprocess
import time
import wave
from pathlib import Path

import edge_tts
import imageio_ffmpeg
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).parent
OUT = ROOT / "build/demo"
URL = os.environ.get("DASHBOARD", "http://127.0.0.1:8001")
W, H = 1920, 1080  # pages are laid out at 1280x720 and zoomed 1.5x
VOICE = os.environ.get("VOICE", "en-IN-PrabhatNeural")
RATE = os.environ.get("RATE", "+8%")
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()

M = json.loads((ROOT / "metrics.json").read_text())["scores"]
MO, DA = M["month_ahead"], M["day_ahead"]


def r1(x):
    return f"{x:.1f}".rstrip("0").rstrip(".")


def gain(seg):
    return MO[seg]["same_slot_28_days_earlier"]["improvement_pct"]


SCRIPT = [
    ("hook", "Every evening, a power utility decides how much electricity Odisha will need tomorrow. "
             "Buy too little, and feeders get shed. Buy too much, and it pays for power nobody uses. "
             "Most of the time, the answer is simply last week's load."),
    ("title", "We are Code Rushers, from Pillai College of Engineering. "
              "We forecast demand on every eleven K V feeder in Odisha, fifteen minutes at a time, a day and a month ahead."),
    ("problem", "The meter data is messy. Almost one reading in five never arrives, feeders go dark for outages and shedding, "
                "and September has only two thirds of its readings. A model that trusts this learns the outages, not the demand."),
    ("method", "So we clean first, setting aside outages and impossible readings. "
               "Then one LightGBM model learns every feeder from its recent days, its weekly rhythm, Odia festivals, voltage and power factor, "
               "using only readings known before the day. "
               "Each forecast carries a likely range from the model's own past misses, and a planner makes the final call."),
    ("dashboard", "This is the planner's dashboard, running on the challenge data. "
                  "It opens on the next delivery day: the network forecast and the evening peak. "
                  "The blue band is the likely range. Hover to read any fifteen-minute block."),
    ("alerts", "Alerts show the control room where to look first: a feeder heading for a new peak, "
               "an outage last week, or a meter that stopped reporting."),
    ("drill", "Every number adds up, from feeder to substation, division and circle. "
              "And for any single feeder, the dashboard explains its forecast in plain words: "
              "which factors pushed it above or below its usual day."),
    ("approve", "The planner stays in charge. The model already knows this day is Durga Puja. "
                "Here the planner raises one division by three percent, and records why. "
                "Every decision is logged, and the schedule downloads as a spreadsheet."),
    ("results", f"A month ahead, which is how October is scored, our error is about {round(MO['all']['model_wape_pct'])} percent, "
                f"against {round(MO['all']['same_slot_28_days_earlier']['wape_pct'])} for the organisers' baseline: "
                f"{r1(gain('all'))} percent less error. A day ahead, it's a third less. "
                f"And it stays ahead at the evening peak, on festival days, and on days with outages."),
    ("close", "It runs on a laptop, and the data never leaves the utility. "
              "Better feeder forecasts mean fewer surprises, fairer load shedding, and less money spent on power nobody needed. "
              "Thank you."),
]

# ---------------------------------------------------------------- voice


async def _tts(text, path):
    subs = []
    with open(path, "wb") as f:
        async for c in edge_tts.Communicate(text, VOICE, rate=RATE, boundary="SentenceBoundary").stream():
            if c["type"] == "audio":
                f.write(c["data"])
            elif c["type"] == "SentenceBoundary":
                subs.append((c["offset"] / 1e7, c["duration"] / 1e7, c["text"]))
    return subs


def lines(text, most=84):
    """Break a sentence into caption lines at punctuation where possible."""
    out = []
    for clause in re.split(r"(?<=[,:;])\s+", text):
        if out and len(out[-1]) + 1 + len(clause) <= most:
            out[-1] += " " + clause
            continue
        while len(clause) > most:
            cut = clause.rfind(" ", 0, most)
            out.append(clause[:cut])
            clause = clause[cut + 1:]
        out.append(clause)
    return out


def speak():
    OUT.mkdir(parents=True, exist_ok=True)
    voice = {}
    for key, text in SCRIPT:
        subs = asyncio.run(_tts(text, OUT / f"{key}.mp3"))
        subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-i", str(OUT / f"{key}.mp3"), str(OUT / f"{key}.wav")], check=True)
        with wave.open(str(OUT / f"{key}.wav")) as w:
            dur = w.getnframes() / w.getframerate()
        caps = []
        for t, d, s in subs:
            parts = lines(s)
            n = sum(map(len, parts))
            for p in parts:
                caps.append((round(t, 2), round(d * len(p) / n, 2), p))
                t += d * len(p) / n
        voice[key] = {"dur": dur, "caps": caps}
    return voice

# ---------------------------------------------------------------- cards


def daily(n=96):
    """An illustrative feeder day: overnight, a morning rise, an evening peak near 22:30."""
    return [.5 + .1 * math.exp(-((i - 34) / 9) ** 2) + .07 * math.exp(-((i - 58) / 12) ** 2) + .4 * math.exp(-((i - 89) / 6.5) ** 2)
            for i in range(n)]


def curve_svg(w=1088, h=200, draw=True, peak_label=None, ticks=True, faint=False):
    v = daily()
    top = max(v)
    xy = [(w * i / 95, h - 28 - (h - 60) * x / top) for i, x in enumerate(v)]
    path = "M" + " L".join(f"{x:.1f} {y:.1f}" for x, y in xy)
    band = ("M" + " L".join(f"{x:.1f} {y - 14 - 10 * (i / 95):.1f}" for i, (x, y) in enumerate(xy))
            + " L" + " L".join(f"{x:.1f} {y + 14 + 10 * (i / 95):.1f}" for i, (x, y) in reversed(list(enumerate(xy)))) + " Z")
    p = max(range(96), key=v.__getitem__)
    px, py = xy[p]
    tick = "".join(f'<line x1="{w * i / 95:.1f}" x2="{w * i / 95:.1f}" y1="{h - 10}" y2="{h - (16 if i % 4 == 0 else 13)}" '
                   f'stroke="{"#9AA3BA" if i % 4 == 0 else "#D5DAE5"}" stroke-width="1.2"/>' for i in range(96)) if ticks else ""
    hours = "".join(f'<text x="{w * i / 95:.1f}" y="{h + 8}" text-anchor="middle">{i // 4:02}:00</text>' for i in range(0, 96, 24)) if ticks else ""
    label = (f'<g class="peak"><circle cx="{px:.1f}" cy="{py:.1f}" r="9" fill="var(--amber)" stroke="#fff" stroke-width="3"/>'
             f'<text x="{px - 16:.1f}" y="{py - 4:.1f}" text-anchor="end" class="pl">{peak_label}</text></g>') if peak_label else ""
    cls = "curve draw" if draw else "curve"
    op = ".35" if faint else "1"
    return (f'<svg viewBox="0 -10 {w} {h + 22}" width="{w}" style="opacity:{op};overflow:visible">{tick}{hours}'
            f'<path d="{band}" fill="var(--band)" class="{"bandin" if draw else ""}"/>'
            f'<path d="{path}" class="{cls}" fill="none" stroke="var(--blue)" stroke-width="3.5" stroke-linecap="round" pathLength="1"/>{label}</svg>')


STYLE = """<style>
html{zoom:1.5}
#__cur{display:none}
:root{--navy:#14234B;--blue:#2F6FD6;--band:#CFDFF1;--amber:#F0A24A;--ink:#1D2547;--mute:#5B6480;--line:#E3E7EF}
*{box-sizing:border-box}
body{margin:0;width:1280px;height:720px;overflow:hidden;background:#fff;color:var(--ink);font:400 24px/1.45 "Segoe UI Variable Text","Segoe UI",sans-serif;
  padding:78px 96px 0;position:relative}
h1{font:650 56px/1.08 "Segoe UI Variable Display","Segoe UI",sans-serif;letter-spacing:-.015em;margin:0 0 20px;max-width:1000px;text-wrap:balance}
.big{font-size:82px;letter-spacing:-.025em}
p{margin:0 0 10px;max-width:880px;color:var(--mute)}
.lede{font-size:30px;line-height:1.35;color:var(--ink);max-width:1040px}
.foot{position:absolute;left:96px;right:96px;bottom:104px;font-size:20px;color:var(--mute)}
.foot b{color:var(--ink);font-weight:600}
svg text{font:500 14px "Segoe UI",sans-serif;fill:#8A92A8}
svg .pl{font:600 22px "Segoe UI Variable Display","Segoe UI",sans-serif;fill:var(--ink)}
.curve.draw{stroke-dasharray:1;stroke-dashoffset:1;animation:draw 3.2s .5s cubic-bezier(.45,.05,.25,1) forwards}
.bandin{opacity:0;animation:in 1s 3.2s forwards}
.peak{opacity:0;transform-box:fill-box;transform-origin:center;animation:pop .6s 3.6s cubic-bezier(.2,.9,.3,1.3) forwards}
@keyframes draw{to{stroke-dashoffset:0}}@keyframes in{to{opacity:1}}@keyframes pop{from{opacity:0;transform:scale(.4)}to{opacity:1;transform:none}}
.cell{opacity:0;animation:in .25s forwards}
.stats{display:flex;gap:64px;margin-top:30px}
.stats div{font-size:20px;color:var(--mute);max-width:270px;line-height:1.35}
.stats b{display:block;font:650 40px/1.1 "Segoe UI Variable Display","Segoe UI",sans-serif;color:var(--ink);margin-bottom:6px}
.steps{display:grid;grid-template-columns:repeat(5,1fr);gap:22px;margin-top:46px;position:relative}
.steps:before{content:"";position:absolute;left:22px;right:60px;top:22px;height:2px;background:var(--line)}
.step{position:relative;opacity:0;transform:translateY(10px);animation:step .6s forwards}
@keyframes step{to{opacity:1;transform:none}}
.step i{display:grid;place-items:center;width:46px;height:46px;border-radius:50%;background:var(--navy);color:#fff;font:600 20px "Segoe UI",sans-serif;font-style:normal;margin-bottom:18px}
.step:last-child i{background:var(--amber);color:var(--navy)}
.step b{display:block;font:650 26px "Segoe UI Variable Display","Segoe UI",sans-serif;margin-bottom:6px}
.step span{font-size:19px;line-height:1.4;color:var(--mute);display:block}
.bars{margin-top:34px;display:grid;grid-template-columns:250px 1fr;gap:16px 28px;align-items:center}
.bars .name{font:600 24px "Segoe UI Variable Display","Segoe UI",sans-serif;grid-row:span 2;line-height:1.25}
.bars .name small{display:block;font:400 18px "Segoe UI",sans-serif;color:var(--mute)}
.bar{display:flex;align-items:center;gap:14px;font-size:20px;color:var(--mute);white-space:nowrap}
.bar i{height:34px;border-radius:0 5px 5px 0;width:0;animation:grow 1.3s cubic-bezier(.2,.7,.2,1) forwards}
.bar b{color:var(--ink);font-size:24px}
@keyframes grow{to{width:var(--w)}}
.gap{grid-column:1/-1;height:12px}
.motif{position:absolute;left:96px;bottom:110px}
</style>"""


def card(body):
    return f'<!doctype html><html><head><meta charset="utf-8">{STYLE}</head><body>{body}</body></html>'


def hook_card(d):
    return card(f"""<h1>Every evening, someone decides how much power Odisha will need tomorrow.</h1>
<div class="motif" style="bottom:70px">{curve_svg(h=300, peak_label="22:30, how much?")}</div>""")


def title_card(d):
    return card(f"""<h1 class="big" style="margin-top:40px">Feeder demand forecast</h1>
<p class="lede">Every 11 kV feeder in Odisha, every 15 minutes, a day and a month ahead.</p>
<div class="motif" style="bottom:250px;left:600px">{curve_svg(w=600, h=150, draw=False, ticks=False, faint=True)}</div>
<div class="foot"><b>Code Rushers</b>, Pillai College of Engineering<br>Dhanraj Jena, Shreyas Hawaldaar, Shravan Kasar, Yash Londhe and Mohan Yadav
<br><span style="font-size:17px">Odisha Energy Innovation Hackathon 2027, problem 1: energy demand forecasting for grid balancing</span></div>""")


def problem_card(d):
    rnd, v = random.Random(7), daily()
    cells, cw, ch = [], 1088 / 96, 22
    for row in range(7):
        state = "ok"
        for i in range(96):
            if state == "ok" and rnd.random() < .02:
                state, left = ("gap", rnd.randint(4, 14)) if rnd.random() < .87 else ("out", rnd.randint(3, 8))
            if state != "ok":
                left -= 1
                if left <= 0:
                    state = "ok"
            fill = {"ok": f'fill="#2F6FD6" fill-opacity="{.25 + .7 * v[i] / max(v):.2f}"',
                    "gap": 'fill="none" stroke="#D5DAE5"', "out": 'fill="#F0A24A"'}[state]
            cells.append(f'<rect class="cell" style="animation-delay:{.3 + i * .022:.2f}s" x="{i * cw + 1:.1f}" y="{row * (ch + 5)}" '
                         f'width="{cw - 2.5:.1f}" height="{ch}" rx="2" {fill}/>')
    return card(f"""<h1>One reading in five never arrives</h1>
<svg viewBox="0 0 1088 185" width="1088" style="margin-top:18px">{''.join(cells)}</svg>
<div class="stats"><div><b>17.8%</b>of readings are missing</div><div><b>2.7%</b>look like outages or load shedding</div>
<div><b>63%</b>of September's readings arrived</div></div>
<div class="foot" style="font-size:17px">A week on one feeder, drawn at the real rates: each row is a day, each cell 15 minutes. Blue is a reading, amber an outage, blank a missing reading.</div>""")


def method_card(d):
    steps = [("Clean", "Set aside outages, shedding and impossible readings"),
             ("Learn", "Recent days at the same time, the weekly rhythm, Odia festivals, voltage and power factor"),
             ("Forecast", "One LightGBM model for every feeder, using only readings known before the day"),
             ("Range", "Measured from the model's own past misses, hour by hour"),
             ("Decide", "A planner approves, and the reason is logged")]
    at = [.0, .2, .42, .68, .9]  # where each step is spoken
    return card(f"""<h1>Clean first, then learn</h1>
<div class="steps">{''.join(f'<div class="step" style="animation-delay:{.3 + a * d:.2f}s"><i>{k + 1}</i><b>{t}</b><span>{s}</span></div>'
                             for k, ((t, s), a) in enumerate(zip(steps, at)))}</div>""")


def results_card(d):
    def pair(name, sub, s, delay):
        m, b = s["model_wape_pct"], s["same_slot_28_days_earlier"]["wape_pct"]
        k = 560 / b
        return (f'<div class="name">{name}<small>{sub}</small></div>'
                f'<div class="bar"><i style="--w:{m * k:.0f}px;background:var(--blue);animation-delay:{delay}s"></i><b>{m:.2f}%</b> our model</div>'
                f'<div class="bar"><i style="--w:{b * k:.0f}px;background:#B8C0D2;animation-delay:{delay}s"></i><b>{b:.2f}%</b> baseline</div>')
    return card(f"""<h1>{r1(gain('all'))}% less error, a month ahead</h1>
<p>Error as a share of load (WAPE), lower is better. Tested on August and September 2026, which the scored model never saw.
The baseline is the organisers': the same 15 minutes, 28 days earlier.</p>
<div class="bars">{pair("A month ahead", "how October is scored", MO["all"], .6)}<div class="gap"></div>
{pair("A day ahead", "from readings two days old", DA["all"], 2.2)}</div>
<div class="foot">Also ahead a month out at the evening peak ({r1(gain('evening_peak_18_to_22'))}% less error),
on festival days ({r1(gain('festival_days'))}%) and on days with outages ({r1(gain('feeder_days_with_an_outage'))}%).</div>""")


def close_card(d):
    return card(f"""<h1 class="big" style="margin-top:30px">Thank you</h1>
<div class="stats" style="margin-top:10px"><div><b>Seconds</b>to forecast a day for every feeder, on a laptop</div>
<div><b>Logged</b>every approval, with who, when and why</div><div><b>Local</b>the data stays with the utility</div></div>
<div class="motif" style="bottom:200px;left:96px">{curve_svg(w=1088, h=110, draw=False, ticks=False, faint=True)}</div>
<div class="foot"><b>Code Rushers</b>, Pillai College of Engineering</div>""")

# ---------------------------------------------------------------- recording

OVERLAY = """(fade) => { if (document.getElementById('__cap')) return;
const Z = parseFloat(getComputedStyle(document.documentElement).zoom) || 1;
const root = document.documentElement, add = (id, css) => { const e = document.createElement('div'); e.id = id; e.style.cssText = css; root.append(e); return e };
const f = add('__fade', 'position:fixed;inset:0;background:#fff;z-index:99996;pointer-events:none;transition:opacity .35s;opacity:' + fade);
const c = add('__cur', 'position:fixed;z-index:99999;width:22px;height:22px;border-radius:50%;background:rgba(240,162,74,.85);border:2px solid #fff;box-shadow:0 1px 4px #0004;pointer-events:none;left:-40px;top:-40px;transform:translate(-50%,-50%);transition:transform .12s');
const cap = add('__cap', 'position:fixed;z-index:99998;left:50%;bottom:28px;transform:translateX(-50%);max-width:1040px;width:max-content;background:rgba(20,35,75,.9);color:#fff;font:500 22px/1.35 "Segoe UI",sans-serif;padding:8px 18px;border-radius:7px;pointer-events:none;opacity:0;transition:opacity .2s;text-align:center');
addEventListener('mousemove', e => { c.style.left = e.clientX / Z + 'px'; c.style.top = e.clientY / Z + 'px' }, true);
addEventListener('mousedown', () => c.style.transform = 'translate(-50%,-50%) scale(.6)', true);
addEventListener('mouseup', () => c.style.transform = 'translate(-50%,-50%)', true);
window.__fade = v => f.style.opacity = v;
window.__caps = (list, spent) => { (window.__capT || []).forEach(clearTimeout); window.__capT = [];
  for (const [t, d, s] of list) { window.__capT.push(setTimeout(() => { cap.textContent = s; cap.style.opacity = 1 }, Math.max(0, t * 1000 - spent)));
    window.__capT.push(setTimeout(() => { if (cap.textContent === s) cap.style.opacity = 0 }, Math.max(0, (t + d) * 1000 - spent + 300))) } };
window.__callout = (sel, text, pad = 8, align = 'left') => { const g = document.querySelector(sel).getBoundingClientRect(),
    r = {left: g.left / Z, top: g.top / Z, right: g.right / Z, bottom: g.bottom / Z, width: g.width / Z}, d = document.createElement('div'); d.className = '__co';
  const top = Math.max(r.top - pad, 6), bottom = Math.min(r.bottom + pad, innerHeight / Z - 6);
  d.style.cssText = `position:fixed;z-index:99997;left:${r.left - pad}px;top:${top}px;width:${r.width + 2 * pad}px;height:${bottom - top}px;border:3px solid #F0A24A;border-radius:10px;pointer-events:none;opacity:0;transform:scale(1.03);transition:opacity .4s,transform .4s cubic-bezier(.2,.7,.2,1)`;
  if (text) { const l = document.createElement('span'); l.textContent = text;
    l.style.cssText = 'position:absolute;' + align + ':-3px;' + (top > 60 ? 'bottom:100%;margin-bottom:8px' : 'top:100%;margin-top:8px') + ';background:#F0A24A;color:#14234B;font:600 18px "Segoe UI",sans-serif;padding:5px 12px;border-radius:6px;white-space:nowrap'; d.append(l) }
  root.append(d); requestAnimationFrame(() => requestAnimationFrame(() => { d.style.opacity = 1; d.style.transform = 'none' })) };
window.__clear = () => document.querySelectorAll('.__co').forEach(d => { d.style.opacity = 0; setTimeout(() => d.remove(), 400) });
window.__zoom = (sel, s) => { const b = document.body, r = document.querySelector(sel).getBoundingClientRect(), rb = b.getBoundingClientRect(),
    cx = r.left + r.width / 2, cy = r.top + r.height / 2;
  b.style.transition = 'transform 1s cubic-bezier(.3,.6,.2,1)'; b.style.transformOrigin = `${(cx - rb.left) / Z}px ${(cy - rb.top) / Z}px`;
  b.style.transform = `translate(${(innerWidth / 2 - cx) / Z}px,${(innerHeight / 2 - cy) / Z}px) scale(${s})` };
window.__unzoom = () => document.body.style.transform = '';
}"""


def record(voice):
    marks = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="msedge")
        ctx = browser.new_context(viewport={"width": W, "height": H}, accept_downloads=True,
                                  record_video_dir=str(OUT), record_video_size={"width": 1920, "height": 1080},
                                  http_credentials={"username": "planner", "password": os.environ["PLANNER_PASSWORD"]})
        page = ctx.new_page()
        t0 = time.monotonic()
        state = {"mark": 0, "dur": 0, "mouse": (W - 120, H - 180)}

        def js(code, arg=None):
            return page.evaluate(code, arg)

        def at(frac):
            """Wait until this share of the scene's narration has been spoken."""
            page.wait_for_timeout(max(0, state["mark"] + frac * state["dur"] - time.monotonic()) * 1000)

        def move(x, y, steps=28):
            page.mouse.move(x, y, steps=steps)
            state["mouse"] = (x, y)

        def click(loc):
            loc.scroll_into_view_if_needed()
            b = loc.bounding_box()
            move(b["x"] + min(b["width"] / 2, 40), b["y"] + b["height"] / 2)
            page.wait_for_timeout(220)
            loc.click()

        def glide(sel, offset=-90):
            js(f"scrollTo({{top:document.querySelector('{sel}').getBoundingClientRect().top+scrollY+{offset},behavior:'smooth'}})")
            page.wait_for_timeout(900)

        def switch(load):
            """Fade to white, change page, fade back in."""
            if marks:
                js("() => window.__fade && __fade(1)")
                page.wait_for_timeout(380)
            load()
            js(OVERLAY, 1)
            page.mouse.move(*state["mouse"])
            page.wait_for_timeout(60)
            js("() => __fade(0)")
            page.wait_for_timeout(300)

        def show(make):
            return lambda: switch(lambda: page.set_content(make(state["dur"])))

        def open_dashboard():
            def go():
                page.goto(URL)
                js("document.documentElement.style.zoom = 1.5")
                page.wait_for_function("!document.querySelector('#headline').textContent.startsWith('Loading')")
                page.wait_for_timeout(400)
            switch(go)

        def dashboard():
            at(.17)
            js("() => __callout('#headline', 'Network forecast and evening peak')")
            at(.5)
            js("() => __clear()")
            js("() => __callout('#chart svg', 'Likely range', 2)")
            at(.68)
            js("() => __clear()")
            svg = page.locator("#chart svg").bounding_box()
            move(svg["x"] + svg["width"] * .3, svg["y"] + svg["height"] * .55, 25)
            for f in (.55, .78, .93):
                move(svg["x"] + svg["width"] * f, svg["y"] + svg["height"] * .5, 45)
                page.wait_for_timeout(500)
            move(W - 100, 220, 20)

        def alerts():
            glide("#alertTitle", -150)
            at(.12)
            js("() => __callout('#alerts', 'Where to look first', 8, 'right')")
            at(.42)
            click(page.locator("#kind"))
            page.select_option("#kind", "peak")
            at(.66)
            page.select_option("#kind", "outage")
            at(.86)
            page.select_option("#kind", "data")
            at(.99)
            js("() => __clear()")
            page.select_option("#kind", "")

        def drill():
            for frac, level in ((.05, "circle"), (.17, "division"), (.29, "substation"), (.41, "feeder")):
                at(frac)
                glide("#childBox", -150)
                before = page.inner_text("#crumbs")
                click(page.locator(f"#children button[data-level={level}]").first)
                page.wait_for_function("t => document.querySelector('#crumbs').innerText !== t", arg=before)
            page.wait_for_selector("#reasonBox:not([hidden])")
            at(.55)
            glide("#reasonBox", -130)
            move(W - 100, 240, 20)
            js("() => __zoom('#reasonBox', 1.32)")
            page.wait_for_timeout(1100)
            js("() => __callout('#reasons', 'Effect of each factor, in kWh over the day', 4)")
            at(.99)
            js("() => { __clear(); __unzoom() }")
            page.wait_for_timeout(900)

        def approve():
            click(page.locator("#crumbs button").first)
            page.wait_for_function("document.querySelector('#crumbs').innerText.trim() === 'All feeders'")
            js("scrollTo({top:0,behavior:'smooth'})")
            page.fill("#day", "2026-10-19")
            page.dispatch_event("#day", "change")
            page.wait_for_function("document.querySelector('#headline').textContent.includes('19 October')")
            at(.1)
            js("() => __callout('#basis', 'The festival calendar is part of the model', 6)")
            at(.32)
            js("() => __clear()")
            glide("#schedule", -230)
            form = page.locator("#schedule form").filter(has_not_text="Approve again").first
            row = form.evaluate("f => f.closest('tr').rowIndex")
            click(form.locator("input[name=pct]"))
            form.locator("input[name=pct]").fill("3")
            click(form.locator("select[name=reason]"))
            form.locator("select[name=reason]").select_option("event")
            click(form.locator("input[name=note]"))
            form.locator("input[name=note]").press_sequentially("Durga Puja crowds", delay=55)
            at(.55)
            click(form.locator("button"))
            page.wait_for_timeout(900)
            js(f"() => __callout('#schedule tr:nth-child({row})', 'Kept on record: who, when and why', 4)")
            at(.82)
            js("() => __clear()")
            click(page.locator("#csv"))

        def nothing():
            pass

        scenes = {"hook": (show(hook_card), nothing), "title": (show(title_card), nothing), "problem": (show(problem_card), nothing),
                  "method": (show(method_card), nothing), "dashboard": (open_dashboard, dashboard), "alerts": (nothing, alerts),
                  "drill": (nothing, drill), "approve": (nothing, approve), "results": (show(results_card), nothing),
                  "close": (show(close_card), nothing)}
        page.set_content(card(""))
        page.wait_for_timeout(300)
        for key, _ in SCRIPT:
            state["dur"] = voice[key]["dur"]
            setup, run = scenes[key]
            setup()
            state["mark"] = time.monotonic()
            marks.append((key, state["mark"] - t0))
            js("([c, s]) => __caps(c, s)", [voice[key]["caps"], 0])
            run()
            at(1)
            page.wait_for_timeout(250)
        end = time.monotonic() - t0 + .6
        page.wait_for_timeout(600)
        video = page.video.path()
        ctx.close()
        browser.close()
    return Path(video), marks, end


def stamp(s):
    return f"{int(s // 3600):02}:{int(s % 3600 // 60):02}:{int(s % 60):02},{int(s % 1 * 1000):03}"


def mix(video, marks, end, voice):
    lead = marks[0][1] - .5  # keep half a second of white before the first card
    length = end - lead
    cmd = [FFMPEG, "-y", "-loglevel", "error", "-ss", f"{lead:.3f}", "-i", str(video)]
    for key, _ in marks:
        cmd += ["-i", str(OUT / f"{key}.wav")]
    delays = "".join(f"[{i + 1}]adelay={int((t - lead) * 1000)}:all=1[a{i}];" for i, (_, t) in enumerate(marks))
    audio = (delays + "".join(f"[a{i}]" for i in range(len(marks))) +
             f"amix=inputs={len(marks)}:normalize=0,loudnorm=I=-16:TP=-1.5,afade=t=out:st={length - .8:.2f}:d=0.8[a]")
    cmd += ["-filter_complex", audio + f";[0:v]fade=t=out:st={length - .8:.2f}:d=0.8:color=white[v]",
            "-map", "[v]", "-map", "[a]", "-t", f"{length:.3f}", "-r", "30", "-c:v", "libx264", "-preset", "slow", "-crf", "18",
            "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-movflags", "+faststart", str(OUT / "demo.mp4")]
    subprocess.run(cmd, check=True)
    srt, n = [], 0
    for key, t in marks:
        for s, d, text in voice[key]["caps"]:
            n += 1
            srt.append(f"{n}\n{stamp(t - lead + s)} --> {stamp(t - lead + s + d)}\n{text}\n")
    (OUT / "demo.srt").write_text("\n".join(srt), encoding="utf-8")
    (OUT / "narration.txt").write_text("\n\n".join(f"[{k}]\n{t}" for k, t in SCRIPT), encoding="utf-8")
    return length


if __name__ == "__main__":
    voice = speak()
    print(f"narration {sum(v['dur'] for v in voice.values()):.0f} s:", {k: round(v["dur"], 1) for k, v in voice.items()})
    if os.environ.get("VOICE_ONLY"):
        raise SystemExit
    video, marks, end = record(voice)
    length = mix(video, marks, end, voice)
    video.unlink()
    print(f"wrote {OUT / 'demo.mp4'} ({length:.0f} s)" + ("  LONGER THAN 3 MINUTES" if length > 180 else ""))
