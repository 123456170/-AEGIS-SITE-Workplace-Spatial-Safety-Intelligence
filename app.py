# ============================================================================
# AEGIS·SITE — Workplace Spatial Safety Intelligence
# Single-file Streamlit operational demo. Synthetic CC0 footage only.
# Privacy-first: no facial recognition, no identity, no productivity scoring,
# no automated disciplinary decisions. Human review is always required.
# ============================================================================
import io
import os
import json
import math
import time
import html
import random
import zipfile
import sqlite3
import hashlib
import tempfile
from collections import deque
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import cv2
from PIL import Image
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

# ----------------------------------------------------------------------------
# Page config (must be first Streamlit call)
# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="AEGIS·SITE — Spatial Safety Intelligence",
    page_icon="🦺",
    layout="wide",
    initial_sidebar_state="expanded",
)

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "aegis_site.db")
SHIFT_START_S = 6 * 3600 + 42 * 60  # 06:42 shift clock

PAL = {
    "bg": "#0B0F14", "surface": "#111823", "overlay": "#16202C", "line": "#24313F",
    "text": "#E7EDF4", "muted": "#93A1B0",
    "amber": "#FFB020", "amber2": "#F97316", "red": "#FF4D4F", "cyan": "#22D3EE",
    "vis": "#A3E635", "green": "#34D399", "blue": "#38BDF8", "magenta": "#E879F9",
}
SEV_COLOR = {"critical": PAL["red"], "warning": PAL["amber"], "info": PAL["blue"],
             "success": PAL["green"], "anomaly": PAL["magenta"]}
STATUS_COLOR = {"Pending": PAL["amber"], "Confirmed": PAL["green"],
                "False alert": PAL["red"], "Needs context": PAL["blue"]}
RULES = {
    "rz":   ("Restricted-zone breach", "critical", "⛔", PAL["red"],     "RESTRICTED ZONE"),
    "ppe":  ("Missing PPE",            "warning",  "🦺", PAL["amber"],   "PPE MISSING"),
    "prox": ("Unsafe proximity",       "critical", "📏", PAL["magenta"], "PROXIMITY"),
    "run":  ("Motion anomaly · running","warning", "🏃", PAL["blue"],    "RUNNING"),
}

CAM_DEFS = {
    "cam1": dict(name="CAM-01 · Loading Dock", short="DOCK", layout="dock",
                 rz=(2.5, 10.8, 19.0, 2.2), ppe=(2.5, 7.6, 19.0, 3.2),
                 walks=[(2.5, 3.0, 19.0, 2.2)],
                 fork=((4.0, 8.8), (20.0, 8.8)),
                 cross=dict(start=(12.0, 4.2), end=(12.0, 11.8), meet_s=8.0, meet_axis="x"),
                 rz_label="RESTRICTED · DOCK EDGE", ppe_label="PPE REQUIRED · HELMET+VEST"),
    "cam2": dict(name="CAM-02 · Aisle B — Forklift Corridor", short="AISLE B", layout="aisle",
                 rz=(8.2, 3.0, 7.6, 10.0), ppe=(8.2, 3.0, 7.6, 10.0),
                 walks=[(6.0, 3.0, 2.0, 10.0), (16.0, 3.0, 2.0, 10.0)],
                 fork=((12.0, 3.6), (12.0, 12.2)),
                 cross=dict(start=(6.9, 7.3), end=(17.1, 7.3), meet_s=3.7, meet_axis="y"),
                 rz_label="RESTRICTED · FORKLIFT AISLE", ppe_label="PPE REQUIRED · HELMET+VEST"),
    "cam3": dict(name="CAM-03 · Packing Line & Robot Cell", short="PACKING", layout="packing",
                 rz=(15.2, 9.6, 5.2, 2.9), ppe=(3.4, 5.6, 17.2, 4.6),
                 walks=[(3.4, 3.0, 17.2, 2.2)],
                 fork=None, conveyor=(4.0, 7.2, 16.0, 1.4),
                 cross=dict(start=(9.0, 4.0), end=(17.8, 10.9), meet_s=None, meet_axis=None),
                 rz_label="RESTRICTED · ROBOT CELL", ppe_label="PPE REQUIRED · HELMET"),
}

SCENARIOS = {
    "Scripted breach": dict(desc="Guaranteed aisle intrusion + near-miss for the live demo.",
                            cross_first=8.0, cross_period=34.0, ppe_missing=1, ppe_first=22.0,
                            ppe_period=40.0, run_first=44.0, run_period=46.0, phantom=0.02, rel=1.0),
    "Calm shift": dict(desc="Compliant crews, walkways only — false-alert baseline.",
                       cross_first=1e9, cross_period=1e9, ppe_missing=0, ppe_first=1e9,
                       ppe_period=1e9, run_first=1e9, run_period=1e9, phantom=0.006, rel=1.0),
    "Rush hour": dict(desc="Eight tracks, frequent crossings, elevated tempo.",
                      cross_first=5.0, cross_period=18.0, ppe_missing=1, ppe_first=14.0,
                      ppe_period=26.0, run_first=15.0, run_period=22.0, phantom=0.03, rel=1.0),
    "PPE audit": dict(desc="Three non-compliant tracks cycle through PPE zones.",
                      cross_first=30.0, cross_period=60.0, ppe_missing=3, ppe_first=6.0,
                      ppe_period=16.0, run_first=1e9, run_period=1e9, phantom=0.015, rel=1.0),
    "Low visibility": dict(desc="Detector reliability degraded to 0.78 — recall stress.",
                           cross_first=8.0, cross_period=30.0, ppe_missing=1, ppe_first=20.0,
                           ppe_period=36.0, run_first=40.0, run_period=44.0, phantom=0.05, rel=0.78),
    "Phantom stress": dict(desc="Hallucinated detections flood the detector — FP stress.",
                           cross_first=12.0, cross_period=40.0, ppe_missing=0, ppe_first=1e9,
                           ppe_period=1e9, run_first=1e9, run_period=1e9, phantom=0.25, rel=0.95),
}
SUITE_EXPECT = {
    "Scripted breach": ("rz+prox caught", lambda s: s["rz"] >= 1 and s["prox"] >= 1),
    "Calm shift": ("≤1 false alert", lambda s: s["fp"] <= 1),
    "Rush hour": ("≥2 breaches caught", lambda s: s["rz"] >= 2),
    "PPE audit": ("≥2 PPE events", lambda s: s["ppe"] >= 2),
    "Low visibility": ("recall ≥ 0.50", lambda s: s["recall"] >= 0.50),
    "Phantom stress": ("FPs surfaced for review", lambda s: s["fp"] >= 1),
}

SEED_TP, SEED_FP, SEED_FN = 118, 9, 13  # prior-shift baseline (clearly labelled in UI)


def default_cfg(cid):
    d = CAM_DEFS[cid]
    return dict(online=True, rz=list(d["rz"]), ppe=list(d["ppe"]), walks=d["walks"],
                rules={"rz": True, "ppe": True, "prox": cid != "cam3", "run": True},
                ppe_req=["Helmet", "Vest"] if cid != "cam3" else ["Helmet"],
                prox_thr=2.2 if cid != "cam3" else 0.8, dwell=0.5, cool=20,
                fork_v=1.5, nwork=4)


# ----------------------------------------------------------------------------
# CSS — hazard-amber ops theme, custom scrollbars, layered background
# ----------------------------------------------------------------------------
CSS = """
<style>
:root { color-scheme: dark; }
html, body, [data-testid="stAppViewContainer"] {
  background: #0B0F14; color: #E7EDF4;
  font-family: "Segoe UI Variable Text","Segoe UI",system-ui,sans-serif;
}
[data-testid="stAppViewContainer"]::before {
  content:""; position:fixed; inset:0; z-index:0; pointer-events:none;
  background:
    radial-gradient(900px 520px at 12% -6%, rgba(255,176,32,.10), transparent 60%),
    radial-gradient(820px 560px at 96% 12%, rgba(34,211,238,.07), transparent 60%),
    radial-gradient(700px 700px at 55% 115%, rgba(232,121,249,.05), transparent 60%);
  animation: auroraDrift 46s ease-in-out infinite alternate;
}
@keyframes auroraDrift { from{transform:translate3d(0,0,0)} to{transform:translate3d(-30px,22px,0)} }
[data-testid="stHeader"] { background: transparent; }
#MainMenu, footer, [data-testid="stToolbar"] { visibility:hidden; height:0; }
.block-container { padding-top: 1.1rem; padding-bottom: 3rem; max-width: 1500px; position:relative; z-index:1; }

::-webkit-scrollbar { width:10px; height:10px; }
::-webkit-scrollbar-track { background:#0B0F14; border-radius:8px; }
::-webkit-scrollbar-thumb { background:linear-gradient(180deg,#FFB020,#B45309); border-radius:8px; border:2px solid #0B0F14; }
::-webkit-scrollbar-thumb:hover { background:#FFC94D; }
* { scrollbar-width:thin; scrollbar-color:#B45309 #0B0F14; }

[data-testid="stSidebar"] { background:#0E141B; border-right:1px solid #22303F; }
[data-testid="stSidebar"] * { color:#E7EDF4; }
.side-h { font-size:.68rem; letter-spacing:.22em; color:#FFB020; font-weight:700;
  margin:1.1rem 0 .35rem; text-transform:uppercase; }
.side-note { font-size:.72rem; color:#93A1B0; line-height:1.45; }

.brandbar { position:sticky; top:0; z-index:60; display:flex; align-items:center; gap:14px;
  padding:10px 16px 12px; margin:-8px -8px 14px;
  background:linear-gradient(115deg, rgba(11,15,20,.96), rgba(16,27,42,.94) 55%, rgba(26,20,8,.96));
  backdrop-filter: blur(8px); border:1px solid #22303F; border-radius:14px; }
.brandmark { width:42px; height:42px; border-radius:10px; display:flex; align-items:center; justify-content:center;
  font-size:22px; background:linear-gradient(140deg,#FFB020,#F97316); box-shadow:0 0 22px rgba(255,176,32,.45); }
.brandname { font-family:"Segoe UI Variable Display","Segoe UI",sans-serif; font-weight:800; font-size:1.32rem; letter-spacing:.04em; }
.brandname em { color:#FFB020; font-style:normal; }
.brandtag { font-size:.62rem; letter-spacing:.3em; color:#93A1B0; text-transform:uppercase; margin-top:2px; }
.hazard { height:7px; border-radius:4px; margin:-6px -8px 16px;
  background:repeating-linear-gradient(45deg,#FFB020 0 14px,#131313 14px 28px);
  background-size:200% 100%; animation:stripeSlide 26s linear infinite; opacity:.85; }
@keyframes stripeSlide { from{background-position:0 0} to{background-position:560px 0} }
.livedot { width:9px; height:9px; border-radius:50%; background:#FF4D4F; display:inline-block;
  box-shadow:0 0 0 0 rgba(255,77,79,.7); animation:pulse 1.6s infinite; }
@keyframes pulse { 0%{box-shadow:0 0 0 0 rgba(255,77,79,.65)} 70%{box-shadow:0 0 0 9px rgba(255,77,79,0)} 100%{box-shadow:0 0 0 0 rgba(255,77,79,0)} }
.chip { display:inline-flex; align-items:center; gap:6px; padding:3px 10px; border-radius:999px;
  border:1px solid #2A3A4C; background:#121A24; font-size:.68rem; letter-spacing:.08em; color:#B9C6D4;
  font-family:"Cascadia Mono","Consolas",monospace; white-space:nowrap; }

.kpigrid { display:grid; grid-template-columns:repeat(6,1fr); gap:10px; margin:6px 0 12px; }
.kpi { background:linear-gradient(160deg,#121A26,#0E141C); border:1px solid #22303F; border-left:4px solid var(--k,#FFB020);
  border-radius:12px; padding:10px 12px; }
.kpi .l { font-size:.6rem; letter-spacing:.18em; color:#93A1B0; text-transform:uppercase; }
.kpi .v { font-family:"Cascadia Mono","Consolas",monospace; font-size:1.35rem; font-weight:700; margin-top:3px; font-variant-numeric:tabular-nums; }
.kpi .d { font-size:.66rem; color:#93A1B0; margin-top:2px; }
@media (max-width:1100px){ .kpigrid{grid-template-columns:repeat(3,1fr);} }
@media (max-width:640px){ .kpigrid{grid-template-columns:repeat(2,1fr);} }

.alertbanner { border-radius:12px; padding:12px 16px; margin:4px 0 10px; border:1px solid;
  display:flex; align-items:center; gap:12px; font-weight:600; }
.alertbanner .big { font-size:.95rem; letter-spacing:.03em; }
.alertbanner .sub { font-size:.72rem; font-weight:400; color:#D5DEE8; margin-top:2px; }
.calm { border-color:#1F3A2E; background:linear-gradient(120deg,#0E1A15,#0E141C); color:#7CE7B8; }

.panel { background:#101823; border:1px solid #22303F; border-radius:14px; padding:12px 14px; }
.panel-h { font-size:.64rem; letter-spacing:.24em; color:#FFB020; font-weight:700; text-transform:uppercase; margin-bottom:8px; }
.feedwrap { max-height:300px; overflow-y:auto; padding-right:4px; }
.feeditem { display:flex; gap:9px; padding:7px 8px; border-radius:9px; margin-bottom:5px;
  border:1px solid #1B2735; background:#0E151F; font-size:.76rem; line-height:1.35; }
.feeditem .t { font-family:"Cascadia Mono","Consolas",monospace; color:#7E8FA0; font-size:.66rem; white-space:nowrap; padding-top:2px; }
.feeditem .dot { width:8px; height:8px; border-radius:50%; margin-top:5px; flex:none; }
.zrow { display:flex; justify-content:space-between; align-items:center; padding:6px 2px; border-bottom:1px dashed #1D2A39; font-size:.78rem; }
.zrow:last-child { border-bottom:none; }
.zpill { font-family:"Cascadia Mono","Consolas",monospace; font-size:.7rem; padding:2px 9px; border-radius:999px; border:1px solid; }

.tbl-wrap { max-height:380px; overflow:auto; border:1px solid #22303F; border-radius:12px; }
table.at { width:100%; border-collapse:collapse; font-size:.76rem; }
table.at th { position:sticky; top:0; background:#141E2A; color:#FFB020; text-align:left;
  font-size:.62rem; letter-spacing:.16em; text-transform:uppercase; padding:9px 10px; border-bottom:1px solid #2A3A4C; z-index:2; }
table.at td { padding:8px 10px; border-bottom:1px solid #182432; color:#D8E1EA; vertical-align:top; }
table.at tr:hover td { background:#121C29; }
.bdg { display:inline-block; padding:2px 9px; border-radius:999px; font-size:.64rem; font-weight:700;
  letter-spacing:.06em; border:1px solid; font-family:"Cascadia Mono","Consolas",monospace; }
.mono { font-family:"Cascadia Mono","Consolas",monospace; font-variant-numeric:tabular-nums; }

.tl { list-style:none; margin:0; padding:0 0 0 14px; border-left:2px solid #2A3A4C; }
.tl li { position:relative; padding:0 0 12px 14px; font-size:.78rem; color:#D8E1EA; }
.tl li::before { content:""; position:absolute; left:-21px; top:3px; width:10px; height:10px; border-radius:50%;
  background:#FFB020; box-shadow:0 0 8px rgba(255,176,32,.6); }
.tl li .tt { font-family:"Cascadia Mono","Consolas",monospace; color:#7E8FA0; font-size:.66rem; margin-right:8px; }

.never { display:flex; gap:10px; align-items:flex-start; padding:9px 10px; border:1px solid #1F3A2E;
  background:#0E1A15; border-radius:10px; margin-bottom:8px; font-size:.8rem; }
.step { display:flex; gap:10px; align-items:center; padding:7px 10px; border-radius:9px; margin-bottom:6px;
  border:1px solid #22303F; background:#0E151F; font-size:.8rem; }
.step.done { border-color:#1F3A2E; background:#0E1A15; }
.caption-plate { font-size:.72rem; color:#93A1B0; margin-top:4px; }

.stTabs [data-baseweb="tab-list"] { gap:6px; background:#0E141B; border:1px solid #22303F; border-radius:12px; padding:6px; }
.stTabs [data-baseweb="tab"] { background:transparent; color:#93A1B0; font-weight:600; letter-spacing:.02em; border-radius:8px; padding:8px 14px; }
.stTabs [aria-selected="true"] { background:#16202C; color:#FFB020 !important; box-shadow:inset 0 -3px 0 #FFB020; }
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display:none; }

.stButton > button, .stDownloadButton > button {
  background:#141E2A; color:#E7EDF4; border:1px solid #2E4054; border-radius:10px; font-weight:600;
  transition:all .18s ease; }
.stButton > button:hover, .stDownloadButton > button:hover {
  border-color:#FFB020; color:#FFC94D; box-shadow:0 0 14px rgba(255,176,32,.25); transform:translateY(-1px); }
.stButton > button[kind="primary"], .stDownloadButton > button[kind="primary"] {
  background:linear-gradient(120deg,#FFB020,#F97316); color:#201400; border:none; font-weight:800; }
.stButton > button[kind="primary"]:hover { color:#201400; box-shadow:0 4px 20px rgba(255,176,32,.45); }

[data-testid="stTextInput"] input, [data-testid="stTextArea"] textarea,
[data-baseweb="select"] > div { background:#121A24 !important; border-color:#2A3A4C !important; color:#E7EDF4 !important; }
div[data-baseweb="popover"] ul { background:#121A24 !important; border:1px solid #2A3A4C; }
div[data-baseweb="popover"] li { color:#E7EDF4 !important; }
div[data-baseweb="popover"] li:hover { background:#1B2836 !important; }
[data-baseweb="tag"] { background:#3A2B08 !important; color:#FFC94D !important; }
[data-testid="stSlider"] [role="slider"] { background:#FFB020 !important; border-color:#FFB020 !important; }
[data-testid="stSlider"] [data-testid="stTickBar"] { display:none; }
[data-testid="stMetric"] { background:#101823; border:1px solid #22303F; border-radius:12px; padding:10px 14px; }
[data-testid="stMetricValue"] { font-family:"Cascadia Mono","Consolas",monospace; }
[data-testid="stImage"] img { border-radius:12px; }
[data-testid="stExpander"] { background:#0E151F; border:1px solid #22303F; border-radius:12px; }
hr { border-color:#22303F; }
.vidframe img { border:1px solid #2A3A4C; box-shadow:0 8px 40px rgba(0,0,0,.55), 0 0 24px rgba(34,211,238,.08); }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ----------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------
def esc(s):
    return html.escape(str(s))


def now_iso():
    return datetime.now().isoformat(timespec="seconds")


def shift_clock(t):
    s = SHIFT_START_S + int(t)
    return f"{s//3600:02d}:{(s%3600)//60:02d}:{s%60:02d}"


def ago(iso):
    try:
        dt = datetime.fromisoformat(iso)
        m = max(0, (datetime.now() - dt).total_seconds() / 60)
        if m < 60: return f"{int(m)}m ago"
        if m < 1440: return f"{int(m/60)}h ago"
        return f"{int(m/1440)}d ago"
    except Exception:
        return iso


def badge(text, color):
    return (f'<span class="bdg" style="color:{color};border-color:{color}55;'
            f'background:{color}18">{esc(text)}</span>')


def table_html(headers, rows, max_h=380):
    th = "".join(f"<th>{esc(h)}</th>" for h in headers)
    tr = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return (f'<div class="tbl-wrap" style="max-height:{max_h}px"><table class="at">'
            f"<thead><tr>{th}</tr></thead><tbody>{tr}</tbody></table></div>")


def jpeg_bytes(rgb, q=86):
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, "JPEG", quality=q)
    return buf.getvalue()


def gif_bytes(frames, dur=140, size=(320, 180)):
    imgs = [Image.fromarray(f).resize(size) for f in frames]
    if not imgs:
        imgs = [Image.new("RGB", size, (10, 14, 20))]
    buf = io.BytesIO()
    imgs[0].save(buf, "GIF", save_all=True, append_images=imgs[1:], duration=dur, loop=0, optimize=True)
    return buf.getvalue()


def mp4_or_gif(frames, fps=8):
    """Best-effort MP4; graceful GIF fallback."""
    if not frames:
        return "clip.gif", gif_bytes([]), "image/gif"
    h, w = frames[0].shape[:2]
    path = None
    try:
        fd, path = tempfile.mkstemp(suffix=".mp4")
        os.close(fd)
        wr = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        if wr.isOpened():
            for f in frames:
                wr.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
            wr.release()
            with open(path, "rb") as fh:
                data = fh.read()
            if len(data) > 2000:
                return "aegis_demo_clip.mp4", data, "video/mp4"
        else:
            wr.release()
    except Exception:
        pass
    finally:
        if path and os.path.exists(path):
            try: os.remove(path)
            except Exception: pass
    return "aegis_demo_clip.gif", gif_bytes(frames, size=(w, h)), "image/gif"


def audio_html(kind):
    beeps = {
        "critical": "play(880,0,.16,'square');play(660,.20,.16,'square');play(880,.40,.22,'square');",
        "warning": "play(520,0,.18,'sine');play(660,.22,.18,'sine');",
        "test": "play(660,0,.15,'sine');play(880,.18,.15,'sine');",
    }.get(kind, "")
    tpl = ("<script>try{const C=window.AudioContext||window.webkitAudioContext;const ctx=new C();"
           "const play=(f,t0,d,tp)=>{const o=ctx.createOscillator(),g=ctx.createGain();o.type=tp;"
           "o.frequency.value=f;o.connect(g);g.connect(ctx.destination);"
           "g.gain.setValueAtTime(0.0001,ctx.currentTime+t0);"
           "g.gain.exponentialRampToValueAtTime(0.11,ctx.currentTime+t0+0.02);"
           "g.gain.exponentialRampToValueAtTime(0.0001,ctx.currentTime+t0+d);"
           "o.start(ctx.currentTime+t0);o.stop(ctx.currentTime+t0+d+0.05);};"
           "ctx.resume().then(()=>{__BEEPS__}).catch(()=>{});}catch(e){}</script>")
    return tpl.replace("__BEEPS__", beeps)


# ----------------------------------------------------------------------------
# SQLite persistence
# ----------------------------------------------------------------------------
def db():
    con = sqlite3.connect(DB_PATH, timeout=8)
    con.row_factory = sqlite3.Row
    return con


def ex(sql, args=()):
    try:
        with db() as con:
            con.execute(sql, args)
    except Exception:
        pass


def q(sql, args=()):
    try:
        with db() as con:
            return [dict(r) for r in con.execute(sql, args).fetchall()]
    except Exception:
        return []


def audit(action, detail, actor="system"):
    ex("INSERT INTO audit(ts,actor,action,detail) VALUES(?,?,?,?)",
       (now_iso(), actor, action, detail))


def _log_cb(action, detail):
    audit(action, detail, actor="supervisor")


def init_db():
    ex("""CREATE TABLE IF NOT EXISTS incidents(
        id TEXT PRIMARY KEY, wall TEXT, cam TEXT, rule TEXT, sev TEXT, track TEXT,
        dur REAL, status TEXT, reviewer TEXT, note TEXT, gt INTEGER, meta TEXT,
        snap BLOB, clip BLOB)""")
    ex("CREATE TABLE IF NOT EXISTS audit(ts TEXT, actor TEXT, action TEXT, detail TEXT)")
    ex("CREATE TABLE IF NOT EXISTS kv(k TEXT PRIMARY KEY, v TEXT)")


def kv_get(k, default=None):
    r = q("SELECT v FROM kv WHERE k=?", (k,))
    return json.loads(r[0]["v"]) if r else default


def kv_set(k, v):
    ex("INSERT INTO kv(k,v) VALUES(?,?) ON CONFLICT(k) DO UPDATE SET v=excluded.v",
       (k, json.dumps(v)))


def insert_incident(inc):
    ex("""INSERT OR REPLACE INTO incidents(id,wall,cam,rule,sev,track,dur,status,reviewer,note,gt,meta,snap,clip)
          VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
       (inc["id"], inc["wall"], inc["cam"], inc["rule"], inc["sev"], inc["track"],
        inc["dur"], inc["status"], inc.get("reviewer", ""), inc.get("note", ""),
        int(inc.get("gt", True)), json.dumps(inc.get("meta", {})),
        inc.get("snap"), inc.get("clip")))
    n = q("SELECT COUNT(*) c FROM incidents")[0]["c"]
    if n > 160:
        ex("""DELETE FROM incidents WHERE id IN (SELECT id FROM incidents
              ORDER BY wall ASC LIMIT ?)""", (n - 160,))
        audit("retention.auto_trim", f"store capped at 160 incidents ({n-160} trimmed)")


# ----------------------------------------------------------------------------
# Geometry + synthetic CCTV renderer (OpenCV)
# ----------------------------------------------------------------------------
def proj(x, y, z, W, H):
    f = W * 0.46
    s = f / (y + 3.2)
    return int(W / 2 + (x - 12.0) * s), int(H * 0.20 + (5.4 - z) * s), s


def in_rect(x, y, r):
    return r[0] <= x <= r[0] + r[2] and r[1] <= y <= r[1] + r[3]


def rect_dist(x, y, r):
    dx = max(r[0] - x, 0, x - (r[0] + r[2]))
    dy = max(r[1] - y, 0, y - (r[1] + r[3]))
    return math.hypot(dx, dy)


def zone_poly(rect, W, H):
    x, y, w, h = rect
    pts = [proj(x, y, 0, W, H)[:2], proj(x + w, y, 0, W, H)[:2],
           proj(x + w, y + h, 0, W, H)[:2], proj(x, y + h, 0, W, H)[:2]]
    return np.array(pts, np.int32)


def draw_zone(frame, rect, W, H, color, alpha, t, label, active, occupancy, show_label):
    ov = frame.copy()
    pts = zone_poly(rect, W, H)
    a = alpha + (0.10 * (0.5 + 0.5 * math.sin(t * 6)) if active else 0)
    cv2.fillPoly(ov, [pts], color)
    cv2.addWeighted(ov, a, frame, 1 - a, 0, frame)
    # marching-ants border
    x, y, w, h = rect
    per, step = 2 * (w + h), 0.45
    n = max(8, int(per / step))
    seg = []
    for i in range(n + 1):
        u = (i * step + (t * 0.9) % (2 * step)) % per
        if u < w: px, py = x + u, y
        elif u < w + h: px, py = x + w, y + (u - w)
        elif u < 2 * w + h: px, py = x + w - (u - w - h), y + h
        else: px, py = x, y + h - (u - 2 * w - h)
        seg.append(proj(px, py, 0.01, W, H)[:2])
    for i in range(0, len(seg) - 1, 2):
        cv2.line(frame, seg[i], seg[i + 1], color, 2, cv2.LINE_AA)
    if show_label:
        cx, cy, s = proj(x + w / 2, y + h, 0, W, H)
        fs = max(0.32, W / 960 * 0.42)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
        cv2.rectangle(frame, (cx - tw // 2 - 6, cy - th - 12), (cx + tw // 2 + 6, cy - 2), (10, 15, 21), -1)
        cv2.rectangle(frame, (cx - tw // 2 - 6, cy - th - 12), (cx + tw // 2 + 6, cy - 2), color, 1)
        cv2.putText(frame, label, (cx - tw // 2, cy - 7), cv2.FONT_HERSHEY_SIMPLEX, fs, color, 1, cv2.LINE_AA)
        if occupancy > 0:
            tag = f"{occupancy} INSIDE"
            cv2.putText(frame, tag, (cx - tw // 2, cy + 12), cv2.FONT_HERSHEY_SIMPLEX, fs * 0.9,
                        (255, 90, 90), 2, cv2.LINE_AA)


def draw_box3d(frame, cx, cy, dx, dy, hw, hl, z0, z1, base, W, H):
    px, py = -dy, dx
    c = [(cx + dx * a + px * b, cy + dy * a + py * b)
         for a in (-hl, hl) for b in (-hw, hw)]
    bot = [proj(x, y, z0, W, H)[:2] for x, y in c]
    top = [proj(x, y, z1, W, H)[:2] for x, y in c]
    faces = [(0, 1), (1, 3), (3, 2), (2, 0)]
    order = sorted(faces, key=lambda f: -(c[f[0]][1] + c[f[1]][1]))
    for k, (i, j) in enumerate(order):
        shade = 0.62 + 0.14 * k
        col = tuple(int(v * shade) for v in base)
        quad = np.array([bot[i], bot[j], top[j], top[i]], np.int32)
        cv2.fillPoly(frame, [quad], col)
    cv2.fillPoly(frame, [np.array(top, np.int32)], tuple(min(255, int(v * 1.12)) for v in base))
    cv2.polylines(frame, [np.array(top, np.int32)], True, (12, 17, 23), 1, cv2.LINE_AA)


def draw_floor(frame, W, H, layout, t):
    H0 = int(H * 0.20)
    frame[:H0] = (9, 12, 17)
    wall_top = proj(12, 13.2, 4.2, W, H)[1]
    wall_bot = proj(12, 13.2, 0, W, H)[1]
    wp = np.array([proj(0.2, 13.2, 0, W, H)[:2], proj(23.8, 13.2, 0, W, H)[:2],
                   proj(23.8, 13.2, 4.2, W, H)[:2], proj(0.2, 13.2, 4.2, W, H)[:2]], np.int32)
    cv2.fillPoly(frame, [wp], (24, 32, 43))
    cv2.rectangle(frame, (0, wall_top), (W, wall_top + max(2, H // 130)), (37, 49, 63), -1)
    if layout == "dock":
        for i, dx in enumerate((6, 12, 18)):
            p0 = proj(dx - 1.6, 13.2, 0, W, H)[:2]; p1 = proj(dx + 1.6, 13.2, 3.1, W, H)[:2]
            cv2.rectangle(frame, p0, p1, (30, 42, 56), -1)
            cv2.rectangle(frame, p0, p1, (48, 62, 78), 1)
            for zz in (0.6, 1.2, 1.8, 2.4):
                yy = proj(dx, 13.2, zz, W, H)[1]
                cv2.line(frame, (p0[0], yy), (p1[0], yy), (40, 53, 68), 1)
            cv2.putText(frame, f"DOCK {i+1}", (p0[0] + 4, p1[1] - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, W / 960 * 0.4, (255, 176, 32), 1, cv2.LINE_AA)
    elif layout == "aisle":
        for dx in range(3, 23, 4):
            p0 = proj(dx, 13.2, 2.5, W, H)[:2]; p1 = proj(dx + 2.4, 13.2, 3.6, W, H)[:2]
            cv2.rectangle(frame, p0, p1, (27, 44, 58), -1)
            cv2.rectangle(frame, p0, p1, (45, 72, 90), 1)
    else:
        cv2.putText(frame, "PACKING LINE 3", proj(8, 13.2, 3.2, W, H)[:2],
                    cv2.FONT_HERSHEY_SIMPLEX, W / 960 * 0.62, (255, 176, 32), 2, cv2.LINE_AA)
        for dx in (16.5, 18.2):
            p0 = proj(dx, 13.2, 1.6, W, H)[:2]; p1 = proj(dx + 1.1, 13.2, 2.7, W, H)[:2]
            cv2.rectangle(frame, p0, p1, (58, 46, 18), -1)
            cv2.rectangle(frame, p0, p1, (255, 176, 32), 1)
    # floor gradient
    for yy in range(wall_bot, H, 3):
        k = (yy - wall_bot) / max(1, H - wall_bot)
        frame[yy:yy + 3] = (int(30 - 13 * k), int(38 - 17 * k), int(48 - 22 * k))
    for gx in range(2, 23, 2):
        cv2.line(frame, proj(gx, 2.4, 0, W, H)[:2], proj(gx, 13.2, 0, W, H)[:2], (36, 45, 56), 1)
    for gy in np.arange(3, 13.3, 1.0):
        cv2.line(frame, proj(1.2, gy, 0, W, H)[:2], proj(22.8, gy, 0, W, H)[:2], (34, 43, 54), 1)
    # ceiling lights + volumetric hint + warm pools
    for lx in (6, 12, 18):
        bx, by, s = proj(lx, 8.5, 4.55, W, H)
        fx, fy, fs = proj(lx, 8.5, 0, W, H)
        cv2.line(frame, (bx, int(H * 0.02)), (bx, by), (40, 50, 62), 1)
        cv2.ellipse(frame, (bx, by), (int(0.5 * s), int(0.14 * s)), 0, 0, 360, (70, 78, 88), -1)
        cv2.ellipse(frame, (bx, by + 2), (int(0.34 * s), int(0.08 * s)), 0, 0, 360, (255, 214, 130), -1)
        cone = frame.copy()
        cv2.fillPoly(cone, [np.array([(bx - int(0.3 * s), by), (bx + int(0.3 * s), by),
                                      (fx + int(2.1 * fs), fy), (fx - int(2.1 * fs), fy)], np.int32)],
                     (255, 200, 110))
        cv2.addWeighted(cone, 0.045, frame, 0.955, 0, frame)
        pool = frame.copy()
        cv2.ellipse(pool, (fx, fy), (int(2.0 * fs), int(0.62 * fs)), 0, 0, 360, (255, 196, 100), -1)
        cv2.addWeighted(pool, 0.06, frame, 0.94, 0, frame)


def draw_layout_props(frame, cam, W, H, t, rng):
    layout = cam["layout"]
    if layout == "aisle":
        for x0, x1 in ((2.2, 6.0), (18.0, 21.8)):
            for bay in np.arange(3.0, 12.4, 3.1):
                draw_box3d(frame, (x0 + x1) / 2, bay + 1.3, 0, 1, (x1 - x0) / 2, 1.3, 0, 3.1,
                           (34, 48, 62), W, H)
                for zz in (1.0, 2.0, 3.0):
                    cv2.line(frame, proj(x0, bay, zz, W, H)[:2], proj(x1, bay, zz, W, H)[:2],
                             (140, 96, 34), max(1, W // 480))
                for k in range(3):
                    bx = x0 + 0.5 + k * (x1 - x0 - 1.0) / 2.2
                    zz = (1.0, 2.0)[k % 2]
                    col = ((138, 109, 74), (94, 106, 122), (185, 138, 47), (62, 107, 122))[(k + int(bay)) % 4]
                    draw_box3d(frame, bx, bay + 0.5, 0, 1, 0.42, 0.4, zz, zz + 0.55, col, W, H)
    elif layout == "dock":
        for px_, py_ in ((3.0, 9.7), (21.0, 9.7), (3.2, 6.1), (20.8, 6.2)):
            draw_box3d(frame, px_, py_, 1, 0, 0.65, 0.55, 0, 0.16, (122, 92, 58), W, H)
            draw_box3d(frame, px_, py_, 1, 0, 0.55, 0.45, 0.16, 0.95, (138, 109, 74), W, H)
    else:
        cx, cy, cw, ch = cam["conveyor"]
        draw_box3d(frame, cx + cw / 2, cy + ch / 2, 1, 0, ch / 2, cw / 2, 0, 0.9, (40, 52, 66), W, H)
        p0 = proj(cx + 0.2, cy + 0.15, 0.92, W, H)[:2]; p1 = proj(cx + cw - 0.2, cy + ch - 0.15, 0.92, W, H)[:2]
        cv2.rectangle(frame, p0, p1, (17, 23, 30), -1)
        for u in np.arange(0.5, cw, 0.8):
            cv2.line(frame, proj(cx + u, cy + 0.15, 0.92, W, H)[:2],
                     proj(cx + u, cy + ch - 0.15, 0.92, W, H)[:2], (45, 58, 72), 1)
        for i in range(6):
            u = (t * 0.55 + i * 2.7) % (cw - 1.0)
            draw_box3d(frame, cx + 0.5 + u, cy + ch / 2, 1, 0, 0.3, 0.3, 0.92, 1.28, (150, 118, 80), W, H)
        # robot cell fence + animated arm
        rz = cam["rz_default"]
        for fx_, fy_ in [(rz[0], rz[1]), (rz[0] + rz[2], rz[1]), (rz[0], rz[1] + rz[3]), (rz[0] + rz[2], rz[1] + rz[3])]:
            b = proj(fx_, fy_, 0, W, H)[:2]; tp = proj(fx_, fy_, 1.5, W, H)[:2]
            cv2.line(frame, b, tp, (255, 176, 32), max(1, W // 480))
        bx, by, s = proj(17.8, 11.0, 0.35, W, H)
        a1 = 1.15 + 0.85 * math.sin(t * 0.7)
        a2 = a1 - 0.9 + 0.5 * math.sin(t * 1.1 + 1)
        j1 = (bx + int(math.cos(a1) * 1.1 * s), by - int(math.sin(a1) * 1.1 * s))
        j2 = (j1[0] + int(math.cos(a2) * 0.85 * s), j1[1] - int(math.sin(a2) * 0.85 * s))
        cv2.circle(frame, (bx, by), max(3, int(0.22 * s)), (70, 78, 90), -1)
        cv2.line(frame, (bx, by), j1, (232, 163, 61), max(2, int(0.14 * s)))
        cv2.line(frame, j1, j2, (232, 163, 61), max(2, int(0.10 * s)))
        cv2.circle(frame, j2, max(2, int(0.08 * s)), (160, 170, 182), -1)
        if math.sin(t * 2.3) > 0.96:
            cv2.circle(frame, j2, max(4, int(0.2 * s)), (255, 245, 210), -1)


def blur_head(frame, cx, cy, r):
    h, w = frame.shape[:2]
    x0, x1 = max(0, cx - r), min(w, cx + r)
    y0, y1 = max(0, cy - r), min(h, cy + r)
    if x1 - x0 > 4 and y1 - y0 > 4:
        roi = frame[y0:y1, x0:x1]
        frame[y0:y1, x0:x1] = cv2.GaussianBlur(roi, (21, 21), 0)


def draw_worker(frame, wk, W, H, t, opts):
    x, y, hd, ph = wk["x"], wk["y"], wk["heading"], wk["phase"]
    dx, dy = math.cos(hd), math.sin(hd)
    px, py = -dy, dx
    stride = 0.26 * math.sin(ph)
    sil = opts["privacy"] == "silhouette"
    body = (38, 49, 63) if sil else (46, 58, 72)
    vest = (38, 49, 63) if sil else ((215, 255, 62) if wk["vest"] else wk["shirt"])
    helm = (38, 49, 63) if sil else (255, 176, 32)
    head_c = (38, 49, 63) if sil else (152, 166, 179)
    fx, fy, s = proj(x, y, 0, W, H)
    # shadow
    ov = frame.copy()
    cv2.ellipse(ov, (fx, fy), (int(0.34 * s), int(0.11 * s)), 0, 0, 360, (0, 0, 0), -1)
    cv2.addWeighted(ov, 0.35, frame, 0.65, 0, frame)
    # trail
    if "Trails" in opts["overlays"] and len(wk["trail"]) > 2:
        tr = list(wk["trail"])
        for i in range(len(tr) - 1):
            k = i / len(tr)
            col = tuple(int(20 + (34 - 20) * k + 0), int(26 + (211 - 26) * k), int(34 + (238 - 34) * k))
            cv2.line(frame, proj(*tr[i], 0.02, W, H)[:2], proj(*tr[i + 1], 0.02, W, H)[:2], col, 1, cv2.LINE_AA)
    joints = {}
    for name, (jx, jy, jz) in {
        "hip": (x, y, 0.95), "sh": (x, y, 1.42), "head": (x, y, 1.60),
        "shL": (x + px * 0.17, y + py * 0.17, 1.40), "shR": (x - px * 0.17, y - py * 0.17, 1.40),
        "kneeL": (x + dx * stride * 0.5 + px * 0.09, y + dy * stride * 0.5 + py * 0.09, 0.50),
        "kneeR": (x - dx * stride * 0.5 - px * 0.09, y - dy * stride * 0.5 - py * 0.09, 0.50),
        "footL": (x + dx * stride + px * 0.10, y + dy * stride + py * 0.10, 0.02),
        "footR": (x - dx * stride - px * 0.10, y - dy * stride - py * 0.10, 0.02),
        "handL": (x + px * 0.24 - dx * stride * 0.8, y + py * 0.24 - dy * stride * 0.8, 0.98),
        "handR": (x - px * 0.24 + dx * stride * 0.8, y - py * 0.24 + dy * stride * 0.8, 0.98),
    }.items():
        joints[name] = proj(jx, jy, jz, W, H)[:2]
    lw = max(2, int(0.075 * s))
    for a, b in (("hip", "kneeL"), ("kneeL", "footL"), ("hip", "kneeR"), ("kneeR", "footR")):
        cv2.line(frame, joints[a], joints[b], body, lw, cv2.LINE_AA)
    for a, b in (("shL", "handL"), ("shR", "handR")):
        cv2.line(frame, joints[a], joints[b], body, max(2, lw - 1), cv2.LINE_AA)
    tw = max(3, int(0.19 * s))
    cv2.line(frame, joints["hip"], joints["sh"], vest, tw * 2, cv2.LINE_AA)
    if wk["vest"] and not sil:
        mid = ((joints["hip"][0] + joints["sh"][0]) // 2, (joints["hip"][1] + joints["sh"][1]) // 2)
        cv2.line(frame, (mid[0] - tw, mid[1]), (mid[0] + tw, mid[1]), (198, 206, 214), max(1, lw // 2))
    hx, hy = joints["head"]
    hr = max(3, int(0.105 * s))
    cv2.circle(frame, (hx, hy), hr, head_c, -1, cv2.LINE_AA)
    if wk["helmet"] and not sil:
        cv2.ellipse(frame, (hx, hy - hr // 4), (int(hr * 1.18), int(hr * 0.95)), 0, 180, 360, helm, -1, cv2.LINE_AA)
        cv2.line(frame, (hx - int(hr * 1.25), hy - hr // 4), (hx + int(hr * 1.25), hy - hr // 4), helm, max(1, lw // 2))
    if opts["privacy"] == "blur":
        blur_head(frame, hx, hy, int(hr * 1.9))
    if "Skeletons" in opts["overlays"]:
        bones = (("hip", "sh"), ("sh", "head"), ("shL", "shR"), ("shL", "handL"), ("shR", "handR"),
                 ("hip", "kneeL"), ("kneeL", "footL"), ("hip", "kneeR"), ("kneeR", "footR"))
        for a, b in bones:
            cv2.line(frame, joints[a], joints[b], (103, 232, 249), 1, cv2.LINE_AA)
        for jpt in joints.values():
            cv2.circle(frame, jpt, 2, (34, 211, 238), -1)
    # detection brackets + chips
    if wk["detected"] and "Labels" in opts["overlays"]:
        viol = bool(wk["viol"])
        col = (255, 77, 79) if viol else (34, 211, 238)
        halfw = int(0.42 * s)
        top = hy - int(hr * 1.7); bot = fy + 2
        L = max(6, int(0.12 * s))
        for bx, by_, sx_, sy_ in ((fx - halfw, top, 1, 1), (fx + halfw, top, -1, 1),
                                  (fx - halfw, bot, 1, -1), (fx + halfw, bot, -1, -1)):
            cv2.line(frame, (bx, by_), (bx + sx_ * L, by_), col, 2)
            cv2.line(frame, (bx, by_), (bx, by_ + sy_ * L), col, 2)
        fs = max(0.30, W / 960 * 0.40)
        label = f"{wk['track']} {wk['conf']:.2f}"
        (tw2, th2), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
        cv2.rectangle(frame, (fx - halfw, top - th2 - 10), (fx - halfw + tw2 + 10, top - 2), (10, 15, 21), -1)
        cv2.rectangle(frame, (fx - halfw, top - th2 - 10), (fx - halfw + tw2 + 10, top - 2), col, 1)
        cv2.putText(frame, label, (fx - halfw + 5, top - 6), cv2.FONT_HERSHEY_SIMPLEX, fs, col, 1, cv2.LINE_AA)
        hcol = (52, 211, 153) if wk["helmet"] else (255, 77, 79)
        vcol = (52, 211, 153) if wk["vest"] else (255, 77, 79)
        cv2.putText(frame, "H", (fx + halfw - 26, top - 6), cv2.FONT_HERSHEY_SIMPLEX, fs, hcol, 2, cv2.LINE_AA)
        cv2.putText(frame, "V", (fx + halfw - 12, top - 6), cv2.FONT_HERSHEY_SIMPLEX, fs, vcol, 2, cv2.LINE_AA)
        if viol:
            tag = RULES[wk["viol"][0]][4]
            if wk["viol"][0] == "prox":
                tag += f" {wk.get('hd', 0):.1f}m"
            cv2.putText(frame, tag, (fx - halfw, bot + 14), cv2.FONT_HERSHEY_SIMPLEX, fs * 0.92,
                        (255, 90, 90), 2, cv2.LINE_AA)


def draw_forklift(frame, fk, W, H, t, opts, thr, ring):
    cx, cy, hd = fk["x"], fk["y"], fk["heading"]
    dx, dy = math.cos(hd), math.sin(hd)
    fx, fy, s = proj(cx, cy, 0, W, H)
    ov = frame.copy()
    cv2.ellipse(ov, (fx, fy), (int(1.3 * s), int(0.42 * s)), 0, 0, 360, (0, 0, 0), -1)
    cv2.addWeighted(ov, 0.35, frame, 0.65, 0, frame)
    if ring and "Proximity ring" in opts["overlays"]:
        pts = [proj(cx + thr * math.cos(a), cy + thr * math.sin(a), 0.01, W, H)[:2]
               for a in np.linspace(0, 2 * math.pi, 29)]
        off = int(t * 3) % 2
        for i in range(off, len(pts) - 1, 2):
            cv2.line(frame, pts[i], pts[i + 1], (255, 176, 32), 1, cv2.LINE_AA)
    draw_box3d(frame, cx - dx * 0.15, cy - dy * 0.15, dx, dy, 0.62, 0.95, 0.12, 1.1, (232, 163, 61), W, H)
    for wx, wy in ((0.55, 0.75), (-0.55, 0.75), (0.55, -0.75), (-0.55, -0.75)):
        wpx, wpy, ws = proj(cx + dx * wy - dy * wx, cy + dy * wy + dx * wx, 0.16, W, H)
        cv2.circle(frame, (wpx, wpy), max(2, int(0.16 * ws)), (15, 20, 26), -1)
    mx, my = cx + dx * 0.95, cy + dy * 0.95
    for off in (-0.3, 0.3):
        b = proj(mx - dy * off, my + dx * off, 0.1, W, H)[:2]
        tp = proj(mx - dy * off, my + dx * off, 2.25, W, H)[:2]
        cv2.line(frame, b, tp, (90, 100, 112), max(2, W // 480))
    for off in (-0.16, 0.16):
        b = proj(mx + dx * 0.15 - dy * off, my + dy * 0.15 + dx * off, 0.06, W, H)[:2]
        tp = proj(mx + dx * 1.25 - dy * off, my + dy * 1.25 + dx * off, 0.06, W, H)[:2]
        cv2.line(frame, b, tp, (154, 167, 180), max(2, int(0.09 * s)))
    for gx, gy in ((0.5, 0.5), (-0.5, 0.5), (0.5, -0.6), (-0.5, -0.6)):
        b = proj(cx + dx * gy - dy * gx, cy + dy * gy + dx * gx, 1.1, W, H)[:2]
        tp = proj(cx + dx * gy - dy * gx, cy + dy * gy + dx * gx, 2.15, W, H)[:2]
        cv2.line(frame, b, tp, (120, 84, 26), max(1, W // 640))
    dpx, dpy, ds = proj(cx - dx * 0.25, cy - dy * 0.25, 1.55, W, H)
    cv2.line(frame, (dpx, dpy + int(0.35 * ds)), (dpx, dpy), (46, 58, 72), max(3, int(0.22 * ds)))
    cv2.circle(frame, (dpx, dpy - int(0.12 * ds)), max(2, int(0.10 * ds)), (152, 166, 179), -1)
    if opts["privacy"] == "blur":
        blur_head(frame, dpx, dpy - int(0.12 * ds), max(6, int(0.2 * ds)))
    blink = math.sin(t * (14 if fk.get("reversing") else 7)) > 0
    bx, by, bs = proj(cx, cy, 2.35, W, H)
    cv2.circle(frame, (bx, by), max(2, int(0.07 * bs)), (255, 176, 32) if blink else (120, 84, 26), -1)
    if blink:
        r = max(8, int(0.35 * bs))
        x0, x1 = max(0, bx - r), min(W, bx + r); y0, y1 = max(0, by - r), min(H, by + r)
        if x1 > x0 and y1 > y0:
            roi = frame[y0:y1, x0:x1].copy()
            glow = roi.copy()
            cv2.circle(glow, (bx - x0, by - y0), r // 2, (255, 200, 90), -1)
            frame[y0:y1, x0:x1] = cv2.addWeighted(glow, 0.45, roi, 0.55, 0)
    if "Labels" in opts["overlays"]:
        fs = max(0.30, W / 960 * 0.40)
        cv2.putText(frame, f"FLT {fk['v']:.1f}m/s", (fx - int(0.6 * s), fy + 16),
                    cv2.FONT_HERSHEY_SIMPLEX, fs, (34, 211, 238), 1, cv2.LINE_AA)


_VIG = {}


def vignette(frame):
    key = frame.shape[:2]
    if key not in _VIG:
        h, w = key
        yy, xx = np.mgrid[0:h, 0:w]
        d = np.sqrt(((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2)
        _VIG[key] = np.clip(1.06 - 0.30 * d ** 2.2, 0.62, 1.0)[..., None].astype(np.float32)
    return np.clip(frame.astype(np.float32) * _VIG[key], 0, 255).astype(np.uint8)


def plate(frame, x, y, text, fg, fs, anchor="left"):
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
    if anchor == "right": x -= tw + 12
    if anchor == "center": x -= tw // 2 + 6
    cv2.rectangle(frame, (x, y), (x + tw + 12, y + th + 10), (8, 12, 17), -1)
    cv2.putText(frame, text, (x + 6, y + th + 4), cv2.FONT_HERSHEY_SIMPLEX, fs, fg, 1, cv2.LINE_AA)
    return tw + 12


def render_frame(eng, cid, W, H, opts):
    cam = eng.cams[cid]
    cfg = eng.cfg[cid]
    t = eng.t
    frame = np.zeros((H, W, 3), np.uint8)
    if not cfg["online"]:
        rng = np.random.default_rng(7)
        frame[:] = rng.integers(18, 42, (H, W, 3), dtype=np.uint8)
        plate(frame, W // 2, H // 2 - 14, "SIGNAL LOST — CAMERA OFFLINE", (255, 176, 32), W / 960 * 0.7, "center")
        return frame
    d = CAM_DEFS[cid]
    draw_floor(frame, W, H, d["layout"], t)
    draw_layout_props(frame, {**d, "rz_default": d["rz"], "conveyor": d.get("conveyor", (0, 0, 1, 1))}, W, H, t, eng.rng)
    active_rules = {i["rule"] for i in cam["active_inc"]}
    if "Zones" in opts["overlays"]:
        occ_rz = sum(1 for wk in cam["workers"] if in_rect(wk["x"], wk["y"], cfg["rz"]))
        occ_ppe = sum(1 for wk in cam["workers"] if in_rect(wk["x"], wk["y"], cfg["ppe"]))
        for wr in cfg["walks"]:
            draw_zone(frame, wr, W, H, (52, 211, 153), 0.06, t, "PEDESTRIAN WALKWAY", False, 0,
                      "Labels" in opts["overlays"])
        draw_zone(frame, cfg["ppe"], W, H, (255, 176, 32), 0.09, t, d["ppe_label"],
                  "ppe" in active_rules, occ_ppe, "Labels" in opts["overlays"])
        draw_zone(frame, cfg["rz"], W, H, (255, 77, 79), 0.13, t, d["rz_label"],
                  "rz" in active_rules, occ_rz, "Labels" in opts["overlays"])
    actors = [("w", wk["y"], wk) for wk in cam["workers"]]
    if cam["fork"]:
        actors.append(("f", cam["fork"]["y"], cam["fork"]))
    for kind, _, obj in sorted(actors, key=lambda a: -a[1]):
        if kind == "w":
            draw_worker(frame, obj, W, H, t, opts)
        else:
            draw_forklift(frame, obj, W, H, t, opts, cfg["prox_thr"], cfg["rules"]["prox"])
    # phantom detections (hallucinated brackets only — visibly a false positive)
    for ph in cam["phantoms"]:
        if "Labels" not in opts["overlays"]:
            break
        fx, fy, s = proj(ph["x"], ph["y"], 0, W, H)
        k = 0.45 + 0.45 * math.sin(t * 18 + ph["x"])
        col = tuple(int(c * k) for c in (34, 211, 238))
        halfw = int(0.4 * s); top = fy - int(1.75 * s)
        cv2.rectangle(frame, (fx - halfw, top), (fx + halfw, fy), col, 1)
        cv2.putText(frame, f"{ph['track']} {ph['conf']:.2f}", (fx - halfw, top - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, W / 960 * 0.38, col, 1, cv2.LINE_AA)
    # proximity lines
    if cam["fork"] and cfg["rules"]["prox"]:
        fk = cam["fork"]
        for wk in cam["workers"]:
            dd = math.hypot(wk["x"] - fk["x"], wk["y"] - fk["y"])
            if dd < cfg["prox_thr"] * 1.6 and wk["detected"]:
                col = (255, 77, 79) if dd < cfg["prox_thr"] else (255, 176, 32)
                p1 = proj(wk["x"], wk["y"], 0.05, W, H)[:2]
                p2 = proj(fk["x"], fk["y"], 0.05, W, H)[:2]
                cv2.line(frame, p1, p2, col, 2, cv2.LINE_AA)
                mid = ((p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2)
                plate(frame, mid[0], mid[1] - 10, f"{dd:.1f} m", col, W / 960 * 0.42, "center")
    frame = vignette(frame)
    frame[::3] = (frame[::3].astype(np.uint16) * 92 // 100).astype(np.uint8)
    fs = max(0.32, W / 960 * 0.44)
    # HUD
    rec_on = (time.time() % 1.2) < 0.8
    plate(frame, 10, 10, f"REC  {d['name'].split(' · ')[0]} — {d['short']}", (235, 240, 246), fs)
    if rec_on:
        # FIX 1: cv2.circle center must be a single (x, y) tuple
        cv2.circle(frame, (24, 10 + int(fs * 14)), max(3, W // 240), (255, 60, 60), -1)
    plate(frame, W - 10, 10, f"{shift_clock(t)}  SHIFT A", (235, 240, 246), fs, "right")
    pmode = {"blur": "HEAD-BLUR", "silhouette": "SILHOUETTE", "none": "MANNEQUIN"}[opts["privacy"]]
    plate(frame, 10, H - int(fs * 26), f"AEGIS·SITE  SYNTHETIC CC0  PRIVACY:{pmode}", (150, 165, 180), fs * 0.85)
    lat = eng.lat[-1] if eng.lat else 0
    plate(frame, W - 10, H - int(fs * 26), f"{eng.fps:.1f} FPS  {lat:.0f} ms", (150, 165, 180), fs * 0.85, "right")
    if active_rules:
        k = 0.5 + 0.5 * math.sin(t * 5)
        col = (255, int(60 + 40 * k), 70)
        cv2.rectangle(frame, (3, 3), (W - 4, H - 4), col, max(3, W // 220))
        r0 = sorted(active_rules, key=lambda r: RULES[r][1] != "critical")[0]
        trk = next((i["track"] for i in cam["active_inc"] if i["rule"] == r0), "")
        plate(frame, W // 2, int(H * 0.075), f"!  {RULES[r0][4]} — {trk}", (255, 110, 110), fs * 1.05, "center")
    if not eng_running(eng):
        plate(frame, W // 2, H // 2 - 12, "||  PAUSED — press play", (255, 200, 90), fs * 1.2, "center")
    if opts.get("cinematic"):
        bar = int(H * 0.10)
        frame[:bar] = (4, 6, 9); frame[H - bar:] = (4, 6, 9)
        cap = cinematic_caption(eng, cid)
        plate(frame, W // 2, H - bar - int(fs * 30), cap, (245, 248, 252), fs * 0.95, "center")
        plate(frame, W - 12, bar + 8, "CINEMATIC DEMO", (255, 176, 32), fs * 0.8, "right")
        if t < 3.2:
            a = min(0.82, 0.82 * (3.2 - t) / 1.2)
            ov = frame.copy()
            ov[:] = (6, 9, 13)
            cv2.addWeighted(ov, a, frame, 1 - a, 0, frame)
            cv2.putText(frame, "AEGIS·SITE", (int(W * 0.30), int(H * 0.46)),
                        cv2.FONT_HERSHEY_DUPLEX, W / 960 * 1.9, (255, 176, 32), 2, cv2.LINE_AA)
            cv2.putText(frame, "A warehouse. A restricted aisle. Ten seconds to proof.",
                        (int(W * 0.22), int(H * 0.56)), cv2.FONT_HERSHEY_SIMPLEX, W / 960 * 0.62,
                        (235, 240, 246), 1, cv2.LINE_AA)
            cv2.putText(frame, "SYNTHETIC DEMO · NO REAL WORKERS · NO IDENTITY",
                        (int(W * 0.28), int(H * 0.64)), cv2.FONT_HERSHEY_SIMPLEX, W / 960 * 0.45,
                        (147, 161, 176), 1, cv2.LINE_AA)
    return frame


def eng_running(eng):
    return st.session_state.get("running", True)


def cinematic_caption(eng, cid):
    cam = eng.cams[cid]
    if any(i["rule"] == "rz" for i in cam["active_inc"]):
        return "RESTRICTED ZONE BREACH — evidence recording, supervisor alerted."
    crosser = next((w for w in cam["workers"] if w["role"] == "crosser"), None)
    if crosser and crosser["state"] == "cross":
        return f"{crosser['track']} crosses into the forklift corridor..."
    recent = [i for i in eng.recent_sealed if eng.t - i[0] < 7]
    if recent:
        return "Evidence sealed: clip + metadata. A human decides what happens next."
    return "Routine shift. Every track anonymized. Every zone watched."


# ----------------------------------------------------------------------------
# Simulation engine (pure — no DB, no Streamlit inside)
# ----------------------------------------------------------------------------
class Engine:
    def __init__(self, seed, scenario):
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.scenario = scenario
        self.t = 0.0
        self.seq = 0
        self.media = True
        self.opts = dict(privacy="blur", overlays=["Zones", "Labels", "Proximity ring"], cinematic=False)
        self.active_cams = list(CAM_DEFS)
        self.cfg = {c: default_cfg(c) for c in CAM_DEFS}
        self.lat = deque(maxlen=240)
        self.fps = 0.0
        self.feed = deque(maxlen=40)
        self.notifs = []
        self.finalized = []
        self.recent_sealed = deque(maxlen=8)
        self.sound_seq = 0
        self.last_sound_sev = "warning"
        self.acked = set()
        self.cams = {}
        for cid in CAM_DEFS:
            self.cams[cid] = self._new_cam(cid)
        self.push_feed("info", "🟢", "sys", "Shift A started · 06:42 · all cameras online · synthetic CC0 feed")

    def _new_cam(self, cid):
        return dict(workers=[], phantoms=[], fork=None, fork_off=0.0, eps={}, eps_closed=deque(maxlen=200),
                    cond={}, last_fire={}, active_inc=[], ring320=deque(maxlen=30), ring480=deque(maxlen=40),
                    tel=dict(occ=deque(maxlen=160), comp=deque(maxlen=160), dist=deque(maxlen=160),
                             anom=deque(maxlen=160), lat=deque(maxlen=160)),
                    stats=dict(tp=0, fp=0, fn=0, per={r: dict(tp=0, fp=0, fn=0) for r in RULES}),
                    sig=None, layout=CAM_DEFS[cid]["layout"], conveyor=CAM_DEFS[cid].get("conveyor"))

    def reset(self, keep_stats=True):
        self.t = 0.0
        for cid in CAM_DEFS:
            old = self.cams[cid]
            new = self._new_cam(cid)
            if keep_stats:
                new["stats"] = old["stats"]
            self.cams[cid] = new
        self.push_feed("info", "🔄", "sys", f"Scenario restarted · {self.scenario} · seed {self.seed}")

    def reseed(self, seed):
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.reset()

    def push_feed(self, sev, icon, cam, msg):
        self.feed.appendleft(dict(wall=now_iso(), t=self.t, sev=sev, icon=icon, cam=cam, msg=msg))

    def _routes(self, cid, idx):
        L = CAM_DEFS[cid]["layout"]
        if L == "aisle":
            xw = 6.9 if idx % 2 == 0 else 17.1
            return [(xw, 3.8), (xw, 12.3)]
        if L == "dock":
            return [(4.5 + idx * 1.7, 4.0), (19.5 - idx * 1.3, 4.6)]
        return [(4.5 + idx * 1.4, 5.9), (18.5 - idx * 1.1, 5.9)]

    def _cross_route(self, cid):
        d = CAM_DEFS[cid]["cross"]
        if CAM_DEFS[cid]["layout"] == "packing":
            sx, sy = d["start"]
            return [(sx, sy), (17.5, 6.2), (21.2, 6.6), (21.2, 10.6), (17.8, 10.9, 4.0)]
        return [d["start"], (*d["end"], 3.0)]

    def _ppe_route(self, cid, idx):
        cfg = self.cfg[cid]
        x, y, w, h = cfg["ppe"]
        cx, cy = x + w * (0.3 + 0.15 * idx), y + h * 0.4
        return [(cx - 3.0, max(3.0, y - 1.6)), (cx, cy, 6.0), (cx + 2.5, cy, 4.0)]

    def _fork_phase(self, cid):
        d = CAM_DEFS[cid]
        if not d["fork"] or d["cross"]["meet_s"] is None:
            return 0.0
        sc = SCENARIOS[self.scenario]
        v = self.cfg[cid]["fork_v"]
        p0, p1 = d["fork"]
        L = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
        T = 2 * (L / v + 1.2)
        start = d["cross"]["start"]
        meet_pt = (p0[0] + (p1[0] - p0[0]) * d["cross"]["meet_s"] / L,
                   p0[1] + (p1[1] - p0[1]) * d["cross"]["meet_s"] / L)
        walk = math.hypot(meet_pt[0] - start[0], meet_pt[1] - start[1])
        t_meet = sc["cross_first"] + walk / 1.2
        return (d["cross"]["meet_s"] / v - t_meet) % T

    def _ensure_workers(self, cid):
        cam, cfg = self.cams[cid], self.cfg[cid]
        sc = SCENARIOS[self.scenario]
        n = cfg["nwork"]
        sig = (n, self.scenario, self.seed)
        if cam["sig"] == sig:
            return
        cam["sig"] = sig
        base = {"cam1": 100, "cam2": 200, "cam3": 300}[cid]
        workers = []
        for i in range(n):
            role = "patrol"
            if i == 0: role = "crosser"
            elif sc["ppe_missing"] and 0 < i <= sc["ppe_missing"]: role = "ppe"
            elif sc["run_first"] < 1e8 and i == sc["ppe_missing"] + 1: role = "runner"
            helmet, vest = True, True
            if role == "ppe":
                vest = i != 1
                helmet = i == 1 or i > 2
                if i == 3: helmet = False
            w = dict(track=f"TRK-{base + i + 1}", role=role, x=0.0, y=0.0, heading=0.0,
                     phase=float(self.rng.uniform(0, 6)), speed=1.15, helmet=helmet, vest=vest,
                     conf_base=float(self.rng.uniform(0.86, 0.97)),
                     shirt=[(58, 74, 92), (74, 63, 85), (57, 80, 90)][i % 3],
                     route=self._routes(cid, i), wp_i=0, wait_until=0.0, state="patrol",
                     next_t=sc["cross_first"] if role == "crosser" else sc["ppe_first"] + (i - 1) * 5,
                     trail=deque(maxlen=30), conf=0.9, detected=True, viol=[], hd=99.0)
            w["x"], w["y"] = w["route"][0][:2]
            workers.append(w)
        cam["workers"] = workers
        cam["fork_off"] = self._fork_phase(cid)
        cam["cond"], cam["eps"], cam["active_inc"] = {}, {}, []

    def inject(self, cid):
        self._ensure_workers(cid)
        cam = self.cams[cid]
        w = cam["workers"][0]
        w["state"] = "patrol"
        w["next_t"] = self.t + 0.2
        sc = SCENARIOS[self.scenario]
        old_first = sc["cross_first"]
        SCENARIOS[self.scenario] = {**sc, "cross_first": self.t + 0.2}
        cam["fork_off"] = self._fork_phase(cid)
        SCENARIOS[self.scenario] = {**sc, "cross_first": old_first}
        self.push_feed("info", "⚡", CAM_DEFS[cid]["short"],
                       f"Hazard injected · {w['track']} re-routed into restricted zone (synthetic control)")

    def _move_worker(self, w, cid, sc, dt):
        if w["role"] == "crosser":
            if w["state"] == "patrol" and self.t >= w["next_t"]:
                w["state"] = "cross"; w["route"] = self._cross_route(cid); w["wp_i"] = 0
            elif w["state"] == "cross" and w["wp_i"] >= len(w["route"]):
                w["state"] = "return"; w["route"] = list(reversed(self._cross_route(cid))); w["wp_i"] = 0
            elif w["state"] == "return" and w["wp_i"] >= len(w["route"]):
                w["state"] = "patrol"; w["route"] = self._routes(cid, 0); w["wp_i"] = 0
                w["next_t"] = self.t + sc["cross_period"]
        elif w["role"] == "ppe":
            if w["state"] == "patrol" and self.t >= w["next_t"]:
                w["state"] = "cross"; w["route"] = self._ppe_route(cid, 1); w["wp_i"] = 0
            elif w["state"] == "cross" and w["wp_i"] >= len(w["route"]):
                w["state"] = "patrol"; w["route"] = self._routes(cid, 1); w["wp_i"] = 0
                w["next_t"] = self.t + sc["ppe_period"]
        speed = 1.2 if w["state"] == "cross" else 1.15
        if w["role"] == "runner":
            k = (self.t - sc["run_first"]) % sc["run_period"] if sc["run_first"] < 1e8 else 1e9
            if 0 <= k < 6:
                speed = 3.1
        w["speed"] = speed
        if w["wp_i"] < len(w["route"]):
            wp = w["route"][w["wp_i"]]
            tx, ty = wp[:2]
            dwell = wp[2] if len(wp) > 2 else 0.0
            dd = math.hypot(tx - w["x"], ty - w["y"])
            # FIX 2: clean dwell handling — the old logic re-armed its deadline every tick,
            # stalling the worker forever at a dwell waypoint (demo froze after one breach).
            if dd < 0.28:
                if dwell <= 0:
                    w["wp_i"] += 1
                    w["wait_until"] = 0.0
                elif w["wait_until"] <= 0:
                    w["wait_until"] = self.t + dwell
                elif self.t >= w["wait_until"]:
                    w["wp_i"] += 1
                    w["wait_until"] = 0.0
            else:
                targ = math.atan2(ty - w["y"], tx - w["x"])
                dh = (targ - w["heading"] + math.pi) % (2 * math.pi) - math.pi
                w["heading"] += dh * min(1, dt * 6)
                wob = 0.05 * math.sin(self.t * 1.7 + w["phase"])
                w["x"] += (math.cos(w["heading"]) * speed - math.sin(w["heading"]) * wob) * dt
                w["y"] += (math.sin(w["heading"]) * speed + math.cos(w["heading"]) * wob) * dt
                w["phase"] += speed * dt * 3.4
        w["x"] = float(np.clip(w["x"], 1.5, 22.5)); w["y"] = float(np.clip(w["y"], 2.7, 13.0))
        w["trail"].append((w["x"], w["y"]))

    def _fork_pose(self, cid):
        d = CAM_DEFS[cid]
        if not d["fork"]:
            return None
        cam = self.cams[cid]
        v = self.cfg[cid]["fork_v"]
        p0, p1 = d["fork"]
        L = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
        tm, pause = L / v, 1.2
        T = 2 * (tm + pause)
        tau = (self.t + cam["fork_off"]) % T
        rev = False
        if tau < tm: s, hd = tau * v, 1
        elif tau < tm + pause: s, hd, rev = L, 1, True
        elif tau < 2 * tm + pause: s, hd = L - (tau - tm - pause) * v, -1
        else: s, hd, rev = 0.0, -1, True
        u = s / L
        hx = (p1[0] - p0[0]) / L * hd; hy = (p1[1] - p0[1]) / L * hd
        return dict(x=p0[0] + (p1[0] - p0[0]) * u, y=p0[1] + (p1[1] - p0[1]) * u,
                    heading=math.atan2(hy, hx), v=v, reversing=rev)

    def _phantoms(self, cid, sc, dt):
        cam, cfg = self.cams[cid], self.cfg[cid]
        cam["phantoms"] = [p for p in cam["phantoms"] if self.t < p["expire"]]
        if self.rng.random() < sc["phantom"] * dt:
            if self.rng.random() < 0.45:
                x = cfg["rz"][0] + self.rng.random() * cfg["rz"][2]
                y = cfg["rz"][1] + self.rng.random() * cfg["rz"][3]
            else:
                x, y = float(self.rng.uniform(4, 20)), float(self.rng.uniform(3, 12.5))
            cam["phantoms"].append(dict(track=f"TRK-9{int(self.rng.integers(10, 99))}", x=x, y=y,
                                        expire=self.t + float(self.rng.uniform(0.6, 1.1)),
                                        conf=float(self.rng.uniform(0.48, 0.62)),
                                        helmet=bool(self.rng.random() < 0.5), vest=bool(self.rng.random() < 0.5),
                                        speed=0.0, detected=True, viol=[], hd=99.0, phantom=True))

    def _detections(self, cid, sc):
        cam = self.cams[cid]
        thr = st.session_state.get("sb_conf", 0.55) if self.media else self._suite_thr
        rel = (st.session_state.get("sb_rel", 0.92) if self.media else self._suite_rel) * sc["rel"]
        for w in cam["workers"]:
            w["conf"] = float(np.clip(w["conf_base"] * rel + 0.03 * math.sin(self.t * 1.7 + w["phase"])
                                      + self.rng.normal(0, 0.015), 0.05, 0.99))
            w["detected"] = w["conf"] >= thr
            w["viol"] = []
        for p in cam["phantoms"]:
            p["detected"] = p["conf"] >= thr

    def _conditions(self, cid, entities):
        cfg = self.cfg[cid]
        cam = self.cams[cid]
        out = {}
        for w in entities:
            if not w.get("detected", True):
                continue
            x, y = w["x"], w["y"]
            hd = 99.0
            if cam["fork"]:
                hd = math.hypot(x - cam["fork"]["x"], y - cam["fork"]["y"])
            elif cam["conveyor"]:
                hd = rect_dist(x, y, cam["conveyor"])
            w["hd"] = hd
            conds = {}
            if cfg["rules"]["rz"] and in_rect(x, y, cfg["rz"]):
                conds["rz"] = dict(sev="critical", detail=CAM_DEFS[cid]["rz_label"])
            if cfg["rules"]["ppe"] and in_rect(x, y, cfg["ppe"]):
                miss = [it for it in cfg["ppe_req"]
                        if (it == "Helmet" and not w["helmet"]) or (it == "Vest" and not w["vest"])]
                if miss:
                    conds["ppe"] = dict(sev="warning", detail="NO " + "+".join(m.upper() for m in miss))
            if cfg["rules"]["prox"] and hd < cfg["prox_thr"]:
                conds["prox"] = dict(sev="critical" if hd < 0.6 * cfg["prox_thr"] else "warning",
                                     detail=f"{hd:.1f} m to machine")
            if cfg["rules"]["run"] and w.get("speed", 0) > 2.3 and any(in_rect(x, y, r) for r in cfg["walks"]):
                conds["run"] = dict(sev="warning", detail=f"{w['speed']:.1f} m/s in walkway")
            for r, meta in conds.items():
                out[(r, w["track"])] = dict(meta=meta, w=w)
                if not w.get("phantom"):
                    w["viol"].append(r)
        return out

    def _rules(self, cid, dt):
        cam, cfg = self.cams[cid], self.cfg[cid]
        # FIX 3: truth copies get their own viol list so missed detections never show violation tags
        truth = self._conditions(cid, [{**w, "detected": True, "viol": []} for w in cam["workers"]])
        # ground-truth episodes (for precision/recall bookkeeping)
        for key in list(cam["eps"]):
            if key not in truth:
                ep = cam["eps"].pop(key)
                ep["end"] = self.t
                if not ep["matched"]:
                    cam["stats"]["fn"] += 1
                    cam["stats"]["per"][key[0]]["fn"] += 1
                cam["eps_closed"].append(ep)
        for key in truth:
            if key not in cam["eps"]:
                cam["eps"][key] = dict(rule=key[0], track=key[1], start=self.t, end=None, matched=False)
        # detector-side conditions with dwell debounce + cooldown
        det = self._conditions(cid, cam["workers"] + cam["phantoms"])
        keys = set(cam["cond"]) | set(det)
        for key in keys:
            st_ = cam["cond"].get(key)
            on = key in det
            if on and st_ is None:
                cam["cond"][key] = dict(since=self.t, off=None, inc=None)
            elif on and st_:
                st_["off"] = None
                if st_["inc"] is None and self.t - st_["since"] >= cfg["dwell"]:
                    last = cam["last_fire"].get(key, -1e9)
                    if self.t - last >= cfg["cool"]:
                        cam["last_fire"][key] = self.t
                        st_["inc"] = self._open_incident(cid, key, det[key])
                if st_["inc"] is not None:
                    inc = st_["inc"]
                    inc["min_d"] = min(inc["min_d"], det[key]["w"].get("hd", 99.0))
                    inc["conf_sum"] += det[key]["w"].get("conf", 0.9)
                    inc["conf_n"] += 1
            elif not on and st_:
                if st_["off"] is None:
                    st_["off"] = self.t
                if st_["inc"] is not None:
                    if self.t - st_["off"] >= 1.2 or self.t - st_["inc"]["t0"] > 22:
                        self._finalize(cid, st_["inc"])
                        del cam["cond"][key]
                else:
                    del cam["cond"][key]

    def _open_incident(self, cid, key, hit):
        cam = self.cams[cid]
        rule, track = key
        self.seq += 1
        meta = hit["meta"]
        inc = dict(id=f"INC-{datetime.now():%m%d}-{self.seq:04d}", rule=rule, track=track,
                   cam=CAM_DEFS[cid]["short"], cid=cid, sev=meta["sev"], detail=meta["detail"],
                   t0=self.t, wall=now_iso(), min_d=hit["w"].get("hd", 99.0),
                   conf_sum=hit["w"].get("conf", 0.9), conf_n=1,
                   phantom=bool(hit["w"].get("phantom")), frames=list(cam["ring320"])[-12:],
                   timeline=[(self.t, f"Violation onset — {meta['detail']}"),
                             (self.t + 0.2, "Supervisor notified · console + email (simulated)"),
                             (self.t + 0.3, "Evidence recording started (pre-roll 1.7 s attached)")],
                   snap=None)
        if self.media:
            inc["snap"] = jpeg_bytes(render_frame(self, cid, 860, 480, self.opts), 84)
        cam["active_inc"].append(inc)
        self.notifs.append(dict(sev=inc["sev"], icon=RULES[rule][2],
                                msg=f"Supervisor notified — {RULES[rule][0]} · {inc['cam']} · {track}"))
        self.push_feed(inc["sev"], RULES[rule][2], inc["cam"],
                       f"{RULES[rule][0]} · {track} · {meta['detail']} — supervisor alerted")
        self.sound_seq += 1
        self.last_sound_sev = inc["sev"]
        return inc

    def _finalize(self, cid, inc):
        cam = self.cams[cid]
        cam["active_inc"] = [i for i in cam["active_inc"] if i is not inc]
        dur = self.t - inc["t0"]
        matched = False
        for ep in list(cam["eps"].values()) + list(cam["eps_closed"]):
            if ep["rule"] == inc["rule"] and ep["track"] == inc["track"]:
                if (ep["end"] or self.t) >= inc["t0"] - 1.0 and ep["start"] <= self.t:
                    ep["matched"] = True
                    matched = True
                    break
        stt = cam["stats"]
        if matched:
            stt["tp"] += 1; stt["per"][inc["rule"]]["tp"] += 1
        else:
            stt["fp"] += 1; stt["per"][inc["rule"]]["fp"] += 1
        inc["timeline"].append((inc["t0"] + dur * 0.5, f"Peak exposure — min distance {inc['min_d']:.1f} m"))
        inc["timeline"].append((self.t - 1.2, "Condition cleared"))
        inc["timeline"].append((self.t, f"Evidence sealed · {dur:.1f}s event · clip + metadata"))
        clip = gif_bytes(inc["frames"]) if (self.media and inc["frames"]) else None
        out = dict(id=inc["id"], wall=inc["wall"], cam=inc["cam"], rule=inc["rule"], sev=inc["sev"],
                   track=inc["track"], dur=round(dur, 1), status="Pending", reviewer="", note="",
                   gt=matched, snap=inc["snap"], clip=clip,
                   meta=dict(detail=inc["detail"], min_distance=round(inc["min_d"], 2),
                             avg_conf=round(inc["conf_sum"] / max(1, inc["conf_n"]), 3),
                             phantom=inc["phantom"], seed=self.seed, scenario=self.scenario,
                             timeline=[(round(tt - inc["t0"], 2), lb) for tt, lb in inc["timeline"]],
                             privacy="anonymized track id · no biometric data"))
        self.finalized.append(out)
        self.recent_sealed.append((self.t, inc["id"]))
        self.push_feed("success", "🧾", inc["cam"],
                       f"Evidence sealed {inc['id']} · {dur:.1f}s · queued for human review")

    def _telemetry(self, cid):
        cam, cfg = self.cams[cid], self.cfg[cid]
        occ = sum(1 for w in cam["workers"] if in_rect(w["x"], w["y"], cfg["rz"]))
        inppe = [w for w in cam["workers"] if in_rect(w["x"], w["y"], cfg["ppe"]) and w["detected"]]
        ok = sum(1 for w in inppe if all((it == "Helmet" and w["helmet"]) or (it == "Vest" and w["vest"])
                                         for it in cfg["ppe_req"]))
        comp = 100.0 * ok / len(inppe) if inppe else 100.0
        dist = min([w["hd"] for w in cam["workers"]] or [9.9])
        tel = cam["tel"]
        tel["occ"].append(occ); tel["comp"].append(comp); tel["dist"].append(min(dist, 9.9))
        hist = np.array(tel["occ"], float)
        z = (occ - hist.mean()) / (hist.std() + 0.4)
        run_boost = 1.5 if any("run" in w["viol"] for w in cam["workers"]) else 0.0
        tel["anom"].append(float(np.clip(abs(z) + run_boost, 0, 3)))

    def step(self, dt, rules=True):
        self.t += dt
        sc = SCENARIOS[self.scenario]
        for cid in self.active_cams:
            if not self.cfg[cid]["online"]:
                continue
            self._ensure_workers(cid)
            cam = self.cams[cid]
            for w in cam["workers"]:
                self._move_worker(w, cid, sc, dt)
            cam["fork"] = self._fork_pose(cid)
            self._phantoms(cid, sc, dt)
            self._detections(cid, sc)
            if rules:
                self._rules(cid, dt)
            self._telemetry(cid)


# ----------------------------------------------------------------------------
# Seed history (synthetic, clearly labelled) + boot
# ----------------------------------------------------------------------------
def seed_history(eng):
    scratch = Engine(seed=411, scenario="Scripted breach")
    scratch.media = True
    scratch.opts = dict(privacy="blur", overlays=["Zones", "Labels"], cinematic=False)
    scratch.step(0.01, rules=False)
    plan = [
        ("cam2", "rz", "critical", "Confirmed", 7, 8.4), ("cam2", "prox", "critical", "Confirmed", 6, 5.2),
        ("cam1", "ppe", "warning", "Confirmed", 5, 11.0), ("cam3", "ppe", "warning", "Pending", 0, 6.6),
        ("cam2", "rz", "critical", "Pending", 0, 4.1), ("cam1", "rz", "critical", "Confirmed", 4, 9.8),
        ("cam3", "rz", "critical", "Pending", 0, 7.3), ("cam2", "run", "warning", "False alert", 3, 3.4),
        ("cam1", "prox", "warning", "Confirmed", 2, 4.8), ("cam2", "ppe", "warning", "Pending", 0, 5.5),
        ("cam3", "run", "warning", "Needs context", 1, 3.9), ("cam2", "rz", "critical", "False alert", 0, 2.8),
    ]
    hours_ago = [160, 130, 96, 5.5, 3.2, 74, 2.1, 50, 27, 1.2, 22, 0.6]
    for i, (cid, rule, sev, status, days_mix, dur) in enumerate(plan):
        cfg = scratch.cfg[cid]
        w = scratch.cams[cid]["workers"][0]
        if rule == "rz":
            w["x"] = cfg["rz"][0] + cfg["rz"][2] * 0.5; w["y"] = cfg["rz"][1] + cfg["rz"][3] * 0.5
        elif rule == "ppe":
            w["x"] = cfg["ppe"][0] + cfg["ppe"][2] * 0.4; w["y"] = cfg["ppe"][1] + cfg["ppe"][3] * 0.5
            w["vest"] = False; w["helmet"] = cid != "cam3"
        elif rule == "prox" and scratch.cams[cid]["fork"]:
            fk = scratch.cams[cid]["fork"]
            w["x"], w["y"] = fk["x"] + 1.3, fk["y"] + 0.4
        else:
            w["x"], w["y"] = cfg["walks"][0][0] + 3, cfg["walks"][0][1] + 1
            w["speed"] = 3.0
        w["viol"] = [rule]
        scratch.t = 11 + i * 0.7
        snap = jpeg_bytes(render_frame(scratch, cid, 480, 270, scratch.opts), 82)
        frames = []
        for k in range(9):
            scratch.step(0.3, rules=False)
            frames.append(render_frame(scratch, cid, 320, 180, scratch.opts))
        wall = (datetime.now() - timedelta(hours=hours_ago[i])).isoformat(timespec="seconds")
        phantom = status == "False alert" and i == 11
        inc = dict(id=f"INC-{datetime.fromisoformat(wall):%m%d}-{9000+i}", wall=wall,
                   cam=CAM_DEFS[cid]["short"], rule=rule, sev=sev, track=w["track"], dur=dur,
                   status=status, reviewer="S. Okafor" if status != "Pending" else "",
                   note={"Confirmed": "Verified against clip. Zone signage refreshed.",
                         "False alert": "Detector hallucination — bracket with no person. Tuned confidence.",
                         "Needs context": "Clip occluded by rack; request second angle."}.get(status, ""),
                   gt=not phantom, snap=snap, clip=gif_bytes(frames),
                   meta=dict(detail=RULES[rule][4], min_distance=1.1 if rule == "prox" else 0.0,
                             avg_conf=0.91, phantom=phantom, seed=411, scenario="seeded prior shift",
                             source="synthetic-demo-seed",
                             timeline=[(0.0, "Violation onset"), (0.2, "Supervisor notified"),
                                       (dur * 0.5, "Peak exposure"), (dur, "Evidence sealed")],
                             privacy="anonymized track id · no biometric data"))
        insert_incident(inc)
    audit("demo.seed", "12 synthetic incidents seeded (CC0 procedural footage)")
    audit("governance.retention", "Retention policy set to 14 days · head-blur masking default")


def init_state():
    if st.session_state.get("boot"):
        return
    init_db()
    seed = kv_get("seed", 20261214)
    eng = Engine(seed, "Scripted breach")
    saved = kv_get("cfg", {})
    for cid, c in saved.items():
        if cid in eng.cfg:
            eng.cfg[cid].update(c)
    if not q("SELECT COUNT(*) c FROM incidents")[0]["c"]:
        seed_history(eng)
    st.session_state.eng = eng
    st.session_state.boot = True
    st.session_state.running = True
    st.session_state.last_wall = time.time()
    st.session_state.tick = 0
    st.session_state.last_sound = 0
    st.session_state.tech = dict(zone=False, suite=False, review=False, report=False)
    st.session_state.trash = None
    st.session_state.export_payload = None
    st.session_state._pend = {}
    st.session_state._pend_iv = {}
    st.session_state._mode_prev = "Operations"
    st.session_state._saved_hash = {}
    eng.push_feed("info", "🛰️", "sys", "Live synthetic feed started · scripted breach expected ≈ 10 s")
    eng.push_feed("info", "🗂️", "sys", "Prior-shift history loaded · 12 incidents · review queue ready")


def apply_pending():
    for k, v in st.session_state.get("_pend", {}).items():
        st.session_state[k] = v
    st.session_state._pend = {}


init_state()
apply_pending()


def read_opts():
    priv_map = {"Head blur (default)": "blur", "Full silhouette": "silhouette", "Mannequin (no masking)": "none"}
    return dict(privacy=priv_map.get(st.session_state.get("sb_privacy", "Head blur (default)"), "blur"),
                overlays=st.session_state.get("sb_overlays", ["Zones", "Labels", "Proximity ring"]),
                cinematic=st.session_state.get("sb_mode", "Operations") == "Cinematic")


def read_cfg(cid):
    eng = st.session_state.eng
    c = dict(eng.cfg[cid])
    g = st.session_state.get
    c["online"] = g(f"online_{cid}", c["online"])
    c["rz"] = [g(f"rz_{a}_{cid}", c["rz"][i]) for i, a in enumerate("xywh")]
    c["ppe"] = [g(f"ppe_{a}_{cid}", c["ppe"][i]) for i, a in enumerate("xywh")]
    c["rules"] = {r: g(f"rule_{r}_{cid}", c["rules"][r]) for r in RULES}
    c["ppe_req"] = g(f"ppe_req_{cid}", c["ppe_req"])
    c["dwell"] = g(f"dwell_{cid}", c["dwell"])
    c["cool"] = g(f"cool_{cid}", c["cool"])
    c["fork_v"] = g(f"fork_v_{cid}", c["fork_v"])
    sel = g("sb_cam", "cam2")
    if cid == sel:
        c["prox_thr"] = g("sb_prox", c["prox_thr"])
        c["nwork"] = int(g("sb_workers", 5))
    return c


def cfg_hash(c):
    return hashlib.md5(json.dumps(c, sort_keys=True, default=str).encode()).hexdigest()[:6]


def live_stats():
    eng = st.session_state.eng
    tp = SEED_TP + sum(st.session_state.eng.cams[c]["stats"]["tp"] for c in CAM_DEFS)
    fp = SEED_FP + sum(st.session_state.eng.cams[c]["stats"]["fp"] for c in CAM_DEFS)
    fn = SEED_FN + sum(st.session_state.eng.cams[c]["stats"]["fn"] for c in CAM_DEFS)
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    return tp, fp, fn, prec, rec


# ----------------------------------------------------------------------------
# Header
# ----------------------------------------------------------------------------
hcol1, hcol2, hcol3 = st.columns([5.2, 2.6, 1.6], vertical_alignment="center")
with hcol1:
    st.markdown(
        '<div class="brandbar"><div class="brandmark">🦺</div>'
        '<div><div class="brandname">AEGIS<em>·SITE</em></div>'
        '<div class="brandtag">Workplace Spatial Safety Intelligence</div></div>'
        '<div style="flex:1"></div>'
        '<span class="chip"><span class="livedot"></span>&nbsp;LIVE</span>'
        '<span class="chip">SYNTHETIC · CC0</span>'
        '<span class="chip">3 CAMS</span></div>', unsafe_allow_html=True)
with hcol2:
    with st.popover("ℹ︎ Quick guide", use_container_width=True):
        st.markdown(
            "**Watch the demo unfold** — a scripted worker breaches the forklift aisle ~10 s after launch. "
            "The supervisor banner fires, evidence is sealed, and the incident lands in Review.\n\n"
            "- **⚡ Inject hazard now** (sidebar) forces a breach on demand\n"
            "- **Cinematic mode** adds story captions for a warehouse demo reel\n"
            "- **Technical mode** guides zone configuration → batch test → review → report\n"
            "- Every alert is **human-reviewed** — no identity, no discipline, ever")
with hcol3:
    st.toggle("🔊 Alert audio", value=True, key="sb_audio",
              help="Two-tone chime on critical alerts, soft tone on warnings. Mutes everything.")
st.markdown('<div class="hazard"></div>', unsafe_allow_html=True)

# ----------------------------------------------------------------------------
# Sidebar — permanently visible live control region
# ----------------------------------------------------------------------------
with st.sidebar:
    st.markdown('<div class="side-h">Demo Director</div>', unsafe_allow_html=True)
    mode = st.radio("Demo mode", ["Operations", "Cinematic", "Technical"], key="sb_mode",
                    horizontal=True, label_visibility="collapsed")
    if mode != st.session_state._mode_prev:
        st.session_state._mode_prev = mode
        if mode == "Cinematic":
            st.session_state.sb_cam = "cam2"
            st.session_state.sb_scenario = "Scripted breach"
            st.session_state.eng.reset()
            st.session_state.running = True
            audit("demo.cinematic", "Cinematic warehouse demo engaged")
        elif mode == "Technical":
            audit("demo.technical", "Technical walkthrough engaged")
    st.selectbox("Recorded scenario", list(SCENARIOS)[:4], key="sb_scenario",
                 format_func=lambda s: f"{s} — {SCENARIOS[s]['desc'][:38]}…")
    st.caption(SCENARIOS[st.session_state.get("sb_scenario", "Scripted breach")]["desc"])
    c1, c2 = st.columns(2)
    if c1.button("⚡ Inject hazard", type="primary", use_container_width=True, key="btn_inject"):
        st.session_state.eng.inject(st.session_state.get("sb_cam", "cam2"))
        st.session_state.running = True
    if c2.button("↺ Restart scene", use_container_width=True, key="btn_restart"):
        st.session_state.eng.reset()
        st.session_state.running = True
    c3, c4 = st.columns(2)
    if c3.button("🎲 Randomize", use_container_width=True, key="btn_rand"):
        ns = int(random.randint(100000, 999999))
        st.session_state.eng.reseed(ns)
        kv_set("seed", ns)
        audit("sim.reseed", f"seed → {ns}")
    if c4.button("🔔 Test chime", use_container_width=True, key="btn_chime"):
        st.session_state.eng.sound_seq += 1
        st.session_state.eng.last_sound_sev = "test"

    st.markdown('<div class="side-h">Camera & Scene</div>', unsafe_allow_html=True)
    st.selectbox("Approved camera feed", list(CAM_DEFS), key="sb_cam",
                 format_func=lambda c: CAM_DEFS[c]["name"])
    st.slider("Simulation speed ×", 0.25, 3.0, 1.0, 0.25, key="sb_speed")
    st.slider("Workers on selected camera", 2, 8, 5, 1, key="sb_workers")

    st.markdown('<div class="side-h">Detection Engine</div>', unsafe_allow_html=True)
    st.slider("Confidence threshold", 0.30, 0.95, 0.55, 0.01, key="sb_conf",
              help="Below threshold = missed detection. Watch brackets vanish and recall drop.")
    st.slider("Detector reliability", 0.60, 1.00, 0.92, 0.01, key="sb_rel",
              help="Simulated model quality. Lower = more misses and hallucinated brackets.")
    st.slider("Unsafe-proximity threshold (m)", 0.8, 4.0, 2.2, 0.1, key="sb_prox")

    sel_cam = st.session_state.get("sb_cam", "cam2")
    ecfg = st.session_state.eng.cfg[sel_cam]
    st.markdown('<div class="side-h">Safety Rules · this camera</div>', unsafe_allow_html=True)
    for r in RULES:
        st.checkbox(f"{RULES[r][2]}  {RULES[r][0]}", value=ecfg["rules"][r], key=f"rule_{r}_{sel_cam}")

    st.markdown('<div class="side-h">Privacy & Overlays</div>', unsafe_allow_html=True)
    st.selectbox("Privacy masking", ["Head blur (default)", "Full silhouette", "Mannequin (no masking)"],
                 key="sb_privacy")
    st.multiselect("Video overlays", ["Zones", "Labels", "Skeletons", "Trails", "Proximity ring"],
                   default=["Zones", "Labels", "Proximity ring"], key="sb_overlays")
    if st.button("⟲ Reset all defaults", use_container_width=True, key="btn_reset"):
        pend = dict(sb_speed=1.0, sb_workers=5, sb_conf=0.55, sb_rel=0.92, sb_prox=2.2,
                    sb_privacy="Head blur (default)", sb_overlays=["Zones", "Labels", "Proximity ring"],
                    sb_scenario="Scripted breach", ret_days=14)
        for cid in CAM_DEFS:
            dc = default_cfg(cid)
            for i, a in enumerate("xywh"):
                pend[f"rz_{a}_{cid}"] = dc["rz"][i]
                pend[f"ppe_{a}_{cid}"] = dc["ppe"][i]
            for r in RULES:
                pend[f"rule_{r}_{cid}"] = dc["rules"][r]
            pend[f"ppe_req_{cid}"] = dc["ppe_req"]
            pend[f"dwell_{cid}"] = dc["dwell"]; pend[f"cool_{cid}"] = dc["cool"]
            pend[f"fork_v_{cid}"] = dc["fork_v"]; pend[f"online_{cid}"] = True
        st.session_state._pend = pend
        audit("config.reset", "All camera configs restored to defaults", actor="supervisor")
        st.rerun()
    st.markdown(
        '<div class="side-note" style="margin-top:14px;border-top:1px dashed #22303F;padding-top:10px">'
        '💼 <b>Licensing (demo)</b> · Growth tier · 3 camera seats · per-camera subscription<br>'
        '🔒 No facial recognition · no productivity scoring · no automated discipline</div>',
        unsafe_allow_html=True)

# ----------------------------------------------------------------------------
# Mode panels
# ----------------------------------------------------------------------------
if mode == "Technical":
    tech = st.session_state.tech
    steps = [("Configure a safety zone (Zones & Cameras tab)", tech["zone"]),
             ("Run the recorded-video test suite (Evaluation tab)", tech["suite"]),
             ("Review an incident & save a decision (Incident Review tab)", tech["review"]),
             ("Export a supervisor report (Reports tab)", tech["report"])]
    done = sum(1 for _, d in steps if d)
    st.markdown('<div class="panel"><div class="panel-h">🧪 Technical Walkthrough — configure zones, test footage, prove the chain</div>',
                unsafe_allow_html=True)
    sc1, sc2 = st.columns([3, 1])
    with sc1:
        st.markdown("".join(
            f'<div class="step {"done" if d else ""}">{"✅" if d else "⬜"} {esc(s)}</div>'
            for s, d in steps), unsafe_allow_html=True)
    with sc2:
        st.progress(done / 4)
        st.metric("Chain verified", f"{done}/4")
        if done == 4:
            st.success("Evidence chain complete ✔")
    st.markdown("</div>", unsafe_allow_html=True)
elif mode == "Cinematic":
    st.markdown(
        '<div class="panel" style="border-color:#3A2B08">'
        '<div class="panel-h">🎬 Cinematic Demo — warehouse hazard, detected & reported</div>'
        '<div style="font-size:.8rem;color:#D8E1EA">Story beats: <span class="mono">SETUP → APPROACH → '
        'BREACH → SUPERVISOR ALERT → HUMAN REVIEW</span>. After the breach, use '
        '<b>🎬 Export clip</b> under the video to download the demo reel (MP4, GIF fallback).</div></div>',
        unsafe_allow_html=True)

# ----------------------------------------------------------------------------
# LIVE panel — auto-running fragment
# ----------------------------------------------------------------------------
@st.fragment(run_every=0.12)
def live_panel():
    eng = st.session_state.eng
    try:
        sel = st.session_state.get("sb_cam", "cam2")
        opts = read_opts()
        eng.opts = opts
        now = time.time()
        wall_dt = min(0.5, now - st.session_state.last_wall)
        st.session_state.last_wall = now
        st.session_state.tick += 1
        tick = st.session_state.tick
        scen = st.session_state.get("sb_scenario", "Scripted breach")
        if eng.scenario != scen:
            eng.scenario = scen
            eng.reset()
        for cid in CAM_DEFS:
            eng.cfg[cid] = read_cfg(cid)
        running = st.session_state.get("running", True)
        t0 = time.perf_counter()
        if running:
            sim_dt = wall_dt * st.session_state.get("sb_speed", 1.0)
            eng.step(sim_dt)
        frame = render_frame(eng, sel, 960, 540, opts)
        # ring buffers
        if running and eng.cfg[sel]["online"]:
            eng.cams[sel]["ring480"].append(render_frame(eng, sel, 480, 270, opts))
            if tick % 2 == 0:
                for cid in CAM_DEFS:
                    if eng.cfg[cid]["online"]:
                        small = render_frame(eng, cid, 320, 180, opts)
                        eng.cams[cid]["ring320"].append(small)
                        for inc in eng.cams[cid]["active_inc"]:
                            if len(inc["frames"]) < 30:
                                inc["frames"].append(small)
        img = jpeg_bytes(frame, 84)
        proc_ms = (time.perf_counter() - t0) * 1000
        if running:
            eng.lat.append(proc_ms)
            eng.fps = 1.0 / max(0.05, wall_dt)
        # drain finalized incidents → DB, toasts, sound
        new_crit = 0
        for inc in eng.finalized:
            insert_incident(inc)
        eng.finalized = []
        for n in eng.notifs[-2:]:
            st.toast(n["msg"], icon=n["icon"])
        eng.notifs = []
        if eng.sound_seq > st.session_state.last_sound:
            if st.session_state.get("sb_audio", True):
                components.html(audio_html(eng.last_sound_sev), height=0)
            st.session_state.last_sound = eng.sound_seq

        # ---- KPI row
        tp, fp, fn, prec, rec = live_stats()
        lat95 = float(np.percentile(eng.lat, 95)) if eng.lat else 0.0
        online = sum(1 for c in CAM_DEFS if eng.cfg[c]["online"])
        tracks = sum(sum(1 for w in eng.cams[c]["workers"] if w["detected"])
                     for c in CAM_DEFS if eng.cfg[c]["online"])
        open_alerts = sum(len(eng.cams[c]["active_inc"]) for c in CAM_DEFS)
        today = q("SELECT COUNT(*) c FROM incidents WHERE wall >= ?",
                  ((datetime.now() - timedelta(hours=24)).isoformat(timespec="seconds"),))
        n24 = today[0]["c"] if today else 0
        kpis = [("Cameras online", f"{online}/3", "approved feeds only", PAL["green"]),
                ("Active tracks", str(tracks), "anonymized · no identity", PAL["cyan"]),
                ("Open alerts", str(open_alerts), "supervisor notified", PAL["red"] if open_alerts else PAL["muted"]),
                ("Incidents · 24 h", str(n24), "evidence sealed", PAL["amber"]),
                ("Live precision", f"{prec*100:.1f}%", "incl. prior-shift baseline", PAL["vis"]),
                ("p95 latency", f"{lat95:.0f} ms", f"{eng.fps:.1f} fps end-to-end", PAL["blue"])]
        st.markdown('<div class="kpigrid">' + "".join(
            f'<div class="kpi" style="--k:{c}"><div class="l">{esc(l)}</div>'
            f'<div class="v">{esc(v)}</div><div class="d">{esc(d)}</div></div>'
            for l, v, d, c in kpis) + "</div>", unsafe_allow_html=True)

        # ---- alert banner
        active = [(cid, i) for cid in CAM_DEFS for i in eng.cams[cid]["active_inc"]
                  if i["id"] not in eng.acked]
        bcol1, bcol2 = st.columns([6, 1])
        with bcol1:
            if active:
                cid, inc = sorted(active, key=lambda a: a[1]["sev"] != "critical")[0]
                glow = 0.35 + 0.3 * math.sin(eng.t * 5)
                col = SEV_COLOR[inc["sev"]]
                dwell = eng.t - inc["t0"]
                st.markdown(
                    f'<div class="alertbanner" style="border-color:{col};background:linear-gradient(120deg,#1A0E10,#141019);'
                    f'box-shadow:0 0 {18+22*glow:.0f}px rgba(255,77,79,{glow:.2f})">'
                    f'<div style="font-size:1.5rem">{RULES[inc["rule"]][2]}</div>'
                    f'<div><div class="big" style="color:{col}">{esc(RULES[inc["rule"]][0].upper())} — '
                    f'{esc(inc["cam"])} · <span class="mono">{esc(inc["track"])}</span></div>'
                    f'<div class="sub">dwell {dwell:.1f}s · {esc(inc["detail"])} · supervisor notified {shift_clock(inc["t0"]+0.2)} · '
                    f'evidence recording{" · +" + str(len(active)-1) + " more" if len(active) > 1 else ""}</div></div></div>',
                    unsafe_allow_html=True)
            else:
                st.markdown(
                    '<div class="alertbanner calm"><div style="font-size:1.3rem">🟢</div>'
                    '<div><div class="big">ALL ZONES NOMINAL</div>'
                    '<div class="sub">Watching restricted zones, PPE compliance, machine proximity & motion anomalies…</div></div></div>',
                    unsafe_allow_html=True)
        with bcol2:
            if active and st.button("✔ Acknowledge", key="btn_ack", use_container_width=True):
                for _, i in active:
                    eng.acked.add(i["id"])
                eng.push_feed("info", "✔", "SUP", f"Supervisor acknowledged {len(active)} alert(s)")
                audit("alert.ack", f"{len(active)} alerts acknowledged", actor="supervisor")

        # ---- video + right rail
        vcol, rcol = st.columns([2.3, 1], gap="medium")
        with vcol:
            st.markdown('<div class="vidframe">', unsafe_allow_html=True)
            st.image(img, use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)
            pc1, pc2, pc3, pc4 = st.columns([1, 1, 1.3, 1.6])
            with pc1:
                if st.button("▶ Play" if not running else "⏸ Pause", key="btn_play", use_container_width=True):
                    st.session_state.running = not running
            with pc2:
                st.download_button("📸 Snapshot", data=jpeg_bytes(frame, 92),
                                   file_name=f"aegis_{CAM_DEFS[sel]['short']}_{shift_clock(eng.t).replace(':','')}.jpg",
                                   mime="image/jpeg", key="dl_snap", use_container_width=True,
                                   on_click=_log_cb, args=("export.snapshot", CAM_DEFS[sel]["short"]))
            with pc3:
                if st.button("🎬 Export clip", key="btn_clip", use_container_width=True,
                             help="Exports the last ~5 s of the selected feed as MP4 (GIF fallback)."):
                    frames = list(eng.cams[sel]["ring480"])
                    if len(frames) >= 6:
                        name, data, mime = mp4_or_gif(frames)
                        st.session_state.export_payload = (name, data, mime)
                        audit("export.demo_clip", f"{name} · {len(frames)} frames", actor="supervisor")
                    else:
                        st.toast("Let the feed run a few seconds first.", icon="⏳")
            with pc4:
                if st.session_state.export_payload:
                    name, data, mime = st.session_state.export_payload
                    st.download_button(f"⬇ {name}", data=data, file_name=name, mime=mime,
                                       key="dl_clip", use_container_width=True, type="primary")
                else:
                    st.markdown(f'<div class="caption-plate mono" style="padding-top:8px">'
                                f'{esc(CAM_DEFS[sel]["name"])}<br>cfg {cfg_hash(eng.cfg[sel])} · seed {eng.seed}</div>',
                                unsafe_allow_html=True)
            # telemetry
            tel = eng.cams[sel]["tel"]
            tc1, tc2, tc3 = st.columns(3)
            with tc1:
                st.caption("Restricted-zone occupancy · anomaly score")
                if len(tel["occ"]) > 2:
                    df = pd.DataFrame({"occupancy": list(tel["occ"]), "anomaly": list(tel["anom"])})
                    st.area_chart(df, height=150, color=[PAL["cyan"], PAL["magenta"]])
            with tc2:
                st.caption("Nearest worker ↔ machine (m)")
                if len(tel["dist"]) > 2:
                    df = pd.DataFrame({"distance": list(tel["dist"]),
                                       "threshold": [eng.cfg[sel]["prox_thr"]] * len(tel["dist"])})
                    st.line_chart(df, height=150, color=[PAL["amber"], PAL["red"]])
            with tc3:
                st.caption("End-to-end pipeline latency (ms)")
                if len(eng.lat) > 2:
                    st.line_chart(pd.DataFrame({"latency": list(eng.lat)}), height=150, color=[PAL["vis"]])
        with rcol:
            cfg = eng.cfg[sel]
            cam = eng.cams[sel]
            occ = sum(1 for w in cam["workers"] if in_rect(w["x"], w["y"], cfg["rz"]))
            comp = cam["tel"]["comp"][-1] if cam["tel"]["comp"] else 100.0
            dist = cam["tel"]["dist"][-1] if cam["tel"]["dist"] else 9.9
            anom = cam["tel"]["anom"][-1] if cam["tel"]["anom"] else 0.0
            zcol = PAL["red"] if occ else PAL["green"]
            pcol = PAL["green"] if comp >= 99 else PAL["amber"]
            dcol = PAL["red"] if dist < cfg["prox_thr"] else PAL["green"]
            st.markdown(
                f'<div class="panel"><div class="panel-h">Spatial State · {esc(CAM_DEFS[sel]["short"])}</div>'
                f'<div class="zrow"><span>⛔ Restricted zone</span><span class="zpill" style="color:{zcol};border-color:{zcol}">{occ} inside</span></div>'
                f'<div class="zrow"><span>🦺 PPE compliance</span><span class="zpill" style="color:{pcol};border-color:{pcol}">{comp:.0f}%</span></div>'
                f'<div class="zrow"><span>📏 Machine clearance</span><span class="zpill" style="color:{dcol};border-color:{dcol}">{dist:.1f} m</span></div>'
                f'<div class="zrow"><span>🌀 Motion anomaly</span><span class="zpill" style="color:{PAL["magenta"]};border-color:{PAL["magenta"]}">z {anom:.2f}</span></div>'
                f'<div class="zrow"><span>🕐 Shift clock</span><span class="zpill mono" style="color:{PAL["cyan"]};border-color:{PAL["cyan"]}">{shift_clock(eng.t)}</span></div>'
                "</div>", unsafe_allow_html=True)
            items = list(eng.feed)[:14]
            fh = ""
            for it in items:
                col = SEV_COLOR.get(it["sev"], PAL["blue"])
                fh += (f'<div class="feeditem"><span class="dot" style="background:{col}"></span>'
                       f'<span class="t">{shift_clock(it["t"])}</span>'
                       f'<span>{it["icon"]} <b>{esc(it["cam"])}</b> — {esc(it["msg"])}</span></div>')
            st.markdown(f'<div class="panel" style="margin-top:10px"><div class="panel-h">Supervisor Feed</div>'
                        f'<div class="feedwrap">{fh}</div></div>', unsafe_allow_html=True)
            last = q("SELECT id,cam,rule,snap,wall FROM incidents ORDER BY wall DESC LIMIT 1")
            if last and last[0]["snap"]:
                st.markdown('<div class="panel" style="margin-top:10px"><div class="panel-h">Latest Evidence</div>',
                            unsafe_allow_html=True)
                st.image(last[0]["snap"], use_container_width=True)
                st.markdown(f'<div class="caption-plate mono">{esc(last[0]["id"])} · {esc(last[0]["cam"])} · '
                            f'{esc(RULES[last[0]["rule"]][0])} · {ago(last[0]["wall"])} — open in Incident Review ↓</div></div>',
                            unsafe_allow_html=True)
    except Exception as e:
        st.session_state.running = False
        st.error(f"Simulation safeguard engaged: {e}. Press ▶ Play to resume.")


live_panel()
st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)

# ----------------------------------------------------------------------------
# Tabs
# ----------------------------------------------------------------------------
tab_review, tab_zones, tab_eval, tab_reports, tab_gov = st.tabs(
    ["🎬 Incident Review", "🗺️ Zones & Cameras", "📊 Evaluation", "📑 Supervisor Reports", "🛡️ Privacy & Governance"])

# ============================ INCIDENT REVIEW ================================
with tab_review:
    @st.fragment(run_every=5)
    def review_panel():
        for k, v in st.session_state.get("_pend_iv", {}).items():
            st.session_state[k] = v
        st.session_state._pend_iv = {}
        eng = st.session_state.eng
        hc1, hc2, hc3 = st.columns([2.4, 1, 1])
        hc1.markdown("### Evidence queue")
        hc1.caption("Auto-refreshes every 5 s · every decision is a human decision · search, filter and sort are live")
        with hc2:
            if st.button("🔥 Critical pending", key="v_crit", use_container_width=True):
                st.session_state._pend_iv = dict(iv_sevs=["critical"], iv_status="Pending", iv_rules=[], iv_cams=[])
                st.rerun(scope="fragment")
        with hc3:
            if st.button("⟲ Clear filters", key="v_clear", use_container_width=True):
                st.session_state._pend_iv = dict(iv_q="", iv_sevs=[], iv_status="All", iv_rules=[], iv_cams=[])
                st.rerun(scope="fragment")
        if st.session_state.trash:
            tc1, tc2 = st.columns([4, 1])
            tc1.warning(f"Deleted {st.session_state.trash['id']} — undo available.")
            if tc2.button("↩ Undo delete", key="btn_undo", use_container_width=True):
                insert_incident(st.session_state.trash)
                audit("incident.undo", st.session_state.trash["id"], actor="supervisor")
                st.session_state.trash = None
                st.toast("Incident restored.", icon="↩")
                st.rerun(scope="fragment")
        fc1, fc2, fc3, fc4, fc5, fc6 = st.columns([1.6, 1.2, 1.3, 1.1, 1.1, 1.1])
        qtxt = fc1.text_input("Search", key="iv_q", placeholder="ID, track, camera…")
        cams_f = fc2.multiselect("Camera", ["DOCK", "AISLE B", "PACKING"], key="iv_cams")
        rules_f = fc3.multiselect("Rule", list(RULES), key="iv_rules",
                                  format_func=lambda r: RULES[r][0])
        sevs_f = fc4.multiselect("Severity", ["critical", "warning"], key="iv_sevs")
        stat_f = fc5.selectbox("Status", ["All", "Pending", "Confirmed", "False alert", "Needs context"], key="iv_status")
        sort_f = fc6.selectbox("Sort", ["Newest", "Oldest", "Longest dwell", "Severity"], key="iv_sort")
        sql, args = "SELECT * FROM incidents WHERE 1=1", []
        if qtxt:
            sql += " AND (id LIKE ? OR track LIKE ? OR cam LIKE ?)"
            args += [f"%{qtxt}%"] * 3
        if cams_f:
            sql += f" AND cam IN ({','.join('?'*len(cams_f))})"; args += cams_f
        if rules_f:
            sql += f" AND rule IN ({','.join('?'*len(rules_f))})"; args += rules_f
        if sevs_f:
            sql += f" AND sev IN ({','.join('?'*len(sevs_f))})"; args += sevs_f
        if stat_f != "All":
            sql += " AND status=?"; args.append(stat_f)
        sql += {"Newest": " ORDER BY wall DESC", "Oldest": " ORDER BY wall ASC",
                "Longest dwell": " ORDER BY dur DESC",
                "Severity": " ORDER BY CASE sev WHEN 'critical' THEN 0 ELSE 1 END, wall DESC"}[sort_f]
        sql += " LIMIT 60"
        rows = q(sql, tuple(args))
        lc, rc = st.columns([1.15, 1], gap="medium")
        with lc:
            st.caption(f"{len(rows)} incident(s) match")
            if not rows:
                st.markdown('<div class="panel" style="text-align:center;padding:30px">'
                            '<div style="font-size:2rem">🗂️</div>No incidents match these filters.<br>'
                            '<span class="caption-plate">Clear filters, or let the live feed produce new evidence.</span></div>',
                            unsafe_allow_html=True)
            else:
                trs = []
                for r in rows:
                    trs.append([f'<span class="mono">{esc(r["id"])}</span>', esc(r["cam"]),
                                badge(RULES[r["rule"]][0], RULES[r["rule"]][3]),
                                badge(r["sev"], SEV_COLOR[r["sev"]]),
                                f'<span class="mono">{esc(r["track"])}</span>',
                                f'{r["dur"]:.1f}s', ago(r["wall"]),
                                badge(r["status"], STATUS_COLOR.get(r["status"], PAL["muted"]))])
                st.markdown(table_html(["ID", "Cam", "Rule", "Sev", "Track", "Dwell", "When", "Status"], trs, 330),
                            unsafe_allow_html=True)
            ids = [r["id"] for r in rows]
            # FIX 4a: sanitize a stale selection before the widget is instantiated
            if st.session_state.get("iv_open", "(select)") not in ["(select)"] + ids:
                st.session_state.iv_open = "(select)"
            sel_id = st.selectbox("Open incident", ["(select)"] + ids, key="iv_open",
                                  format_func=lambda i: i if i == "(select)" else
                                  next(f"{r['id']} · {r['cam']} · {RULES[r['rule']][0]}" for r in rows if r["id"] == i))
        with rc:
            inc = next((r for r in rows if r["id"] == sel_id), None)
            if not inc:
                st.markdown('<div class="panel" style="text-align:center;padding:40px">'
                            '<div style="font-size:2.2rem">🔍</div><b>Select an incident to open the evidence drawer</b><br>'
                            '<span class="caption-plate">Snapshot · animated clip · spatial timeline · human decision · evidence pack</span></div>',
                            unsafe_allow_html=True)
            else:
                meta = json.loads(inc["meta"] or "{}")
                st.markdown(
                    f'<div class="panel"><div class="panel-h">Evidence Drawer</div>'
                    f'<div style="font-size:1.05rem;font-weight:700" class="mono">{esc(inc["id"])}</div>'
                    f'<div style="margin:6px 0">{badge(RULES[inc["rule"]][0], RULES[inc["rule"]][3])} '
                    f'{badge(inc["sev"], SEV_COLOR[inc["sev"]])} {badge(inc["status"], STATUS_COLOR.get(inc["status"], PAL["muted"]))} '
                    f'{badge(inc["cam"], PAL["cyan"])} {badge(inc["track"], PAL["muted"])}'
                    f'{" " + badge("PHANTOM · detector FP", PAL["magenta"]) if meta.get("phantom") else ""}</div>'
                    f'<div class="caption-plate">{esc(meta.get("detail",""))} · dwell {inc["dur"]:.1f}s · '
                    f'min clearance {meta.get("min_distance",0):.1f} m · avg conf {meta.get("avg_conf",0):.2f} · {esc(inc["wall"])}</div></div>',
                    unsafe_allow_html=True)
                ic1, ic2 = st.columns(2)
                with ic1:
                    st.caption("Onset snapshot (privacy-masked)")
                    if inc["snap"]:
                        st.image(inc["snap"], use_container_width=True)
                with ic2:
                    st.caption("Incident clip · pre-roll + event + post-roll")
                    if inc["clip"]:
                        st.image(inc["clip"], use_container_width=True)
                        st.download_button("⬇ Clip (GIF)", data=inc["clip"], file_name=f"{inc['id']}.gif",
                                           mime="image/gif", key=f"dl_gif_{inc['id']}",
                                           on_click=_log_cb, args=("export.clip", inc["id"]))
                        with st.expander("Frame-by-frame scrubber"):
                            try:
                                gif = Image.open(io.BytesIO(inc["clip"]))
                                n = getattr(gif, "n_frames", 1)
                                fi = st.slider("Frame", 0, n - 1, 0, key=f"scrub_{inc['id']}")
                                gif.seek(fi)
                                st.image(gif.convert("RGB"), use_container_width=True)
                            except Exception:
                                st.caption("Scrubber unavailable for this clip.")
                st.markdown('<div class="panel" style="margin-top:8px"><div class="panel-h">Incident Timeline</div><ul class="tl">'
                            + "".join(f'<li><span class="tt">+{tt:.1f}s</span>{esc(lb)}</li>'
                                      for tt, lb in meta.get("timeline", []))
                            + "</ul></div>", unsafe_allow_html=True)
                with st.expander("Raw metadata (JSON)"):
                    st.json({k: inc[k] for k in ("id", "wall", "cam", "rule", "sev", "track", "dur", "status", "gt")} | meta)
                st.markdown("**Human review — required before any action**")
        with rc if inc else st.container():
            if inc:
                rv1, rv2 = st.columns([1.4, 1.6])
                # FIX 4b: per-incident widget keys so notes/decisions never leak across incidents
                reviewer = rv1.text_input("Reviewer", value=inc["reviewer"] or "S. Okafor — Shift Supervisor",
                                          key=f"iv_name_{inc['id']}")
                decision = rv2.radio("Decision", ["Confirmed", "False alert", "Needs context"],
                                     horizontal=True, key=f"iv_dec_{inc['id']}",
                                     index=["Confirmed", "False alert", "Needs context"].index(inc["status"])
                                     if inc["status"] in ("Confirmed", "False alert", "Needs context") else 0)
                note = st.text_area("Review note", value=inc["note"], key=f"iv_note_{inc['id']}", height=68,
                                    placeholder="Context for the safety team — never an automated disciplinary record.")
                ac1, ac2, ac3 = st.columns([1.4, 1.4, 1])
                if ac1.button("💾 Save review", type="primary", key="btn_review", use_container_width=True):
                    ex("UPDATE incidents SET status=?, reviewer=?, note=? WHERE id=?",
                       (decision, reviewer, note, inc["id"]))
                    audit("incident.review", f"{inc['id']} → {decision}", actor=reviewer)
                    st.session_state.tech["review"] = True
                    st.session_state.eng.push_feed("info", "🧑‍⚖️", inc["cam"],
                                                   f"{inc['id']} reviewed → {decision} by {reviewer.split(' — ')[0]}")
                    st.toast(f"Review saved: {inc['id']} → {decision}", icon="✅")
                    st.rerun(scope="fragment")
                zbuf = io.BytesIO()
                with zipfile.ZipFile(zbuf, "w", zipfile.ZIP_DEFLATED) as z:
                    if inc["snap"]: z.writestr(f"{inc['id']}/snapshot.jpg", inc["snap"])
                    if inc["clip"]: z.writestr(f"{inc['id']}/clip.gif", inc["clip"])
                    z.writestr(f"{inc['id']}/metadata.json", json.dumps(
                        {k: inc[k] for k in ("id", "wall", "cam", "rule", "sev", "track", "dur", "status", "reviewer", "note")} | meta, indent=2))
                    z.writestr(f"{inc['id']}/GOVERNANCE.txt",
                               "AEGIS·SITE evidence pack. Synthetic CC0 footage. Anonymized track IDs only.\n"
                               "No facial recognition, no identity resolution, no productivity scoring.\n"
                               "Human review required before any workplace action. Retention policy applies.")
                ac2.download_button("📦 Evidence pack (ZIP)", data=zbuf.getvalue(),
                                    file_name=f"{inc['id']}_evidence.zip", mime="application/zip",
                                    key=f"dl_zip_{inc['id']}", use_container_width=True,
                                    on_click=_log_cb, args=("export.evidence_pack", inc["id"]))
                if ac3.button("🗑 Delete", key="btn_del", use_container_width=True):
                    st.session_state.trash = inc
                    ex("DELETE FROM incidents WHERE id=?", (inc["id"],))
                    audit("incident.delete", inc["id"], actor="supervisor")
                    st.session_state._pend_iv = {"iv_open": "(select)"}
                    st.toast(f"{inc['id']} deleted — Undo available above.", icon="🗑")
                    st.rerun(scope="fragment")
    review_panel()

# ============================ ZONES & CAMERAS ================================
with tab_zones:
    sel = st.session_state.get("sb_cam", "cam2")
    d = CAM_DEFS[sel]
    ecfg = st.session_state.eng.cfg[sel]
    st.markdown(f"### 🗺️ Camera-level configuration — {d['name']}")
    st.caption("Every control applies to the live feed instantly. Zones are world-space rectangles in metres; "
               "the technical demo is: reshape a zone here, then run the recorded-video suite in Evaluation.")
    zc1, zc2, zc3 = st.columns([1, 1, 1.3], gap="medium")
    with zc1:
        st.markdown("**⛔ Restricted zone**")
        rz = []
        for i, (a, lb, lo, hi) in enumerate([("x", "Left edge (m)", 1.0, 21.0), ("y", "Near edge (m)", 2.7, 12.5),
                                             ("w", "Width (m)", 1.0, 18.0), ("h", "Depth (m)", 0.8, 10.0)]):
            rz.append(st.slider(lb, lo, hi, float(ecfg["rz"][i]), 0.1, key=f"rz_{a}_{sel}"))
        st.markdown("**🦺 PPE-required zone**")
        for i, (a, lb, lo, hi) in enumerate([("x", "Left edge (m) ", 1.0, 21.0), ("y", "Near edge (m) ", 2.7, 12.5),
                                             ("w", "Width (m) ", 1.0, 18.0), ("h", "Depth (m) ", 0.8, 10.0)]):
            st.slider(lb, lo, hi, float(ecfg["ppe"][i]), 0.1, key=f"ppe_{a}_{sel}")
    with zc2:
        st.markdown("**Rule parameters**")
        st.multiselect("Required PPE in zone", ["Helmet", "Vest"], default=ecfg["ppe_req"], key=f"ppe_req_{sel}")
        st.slider("Dwell before alert (s)", 0.2, 2.0, float(ecfg["dwell"]), 0.1, key=f"dwell_{sel}",
                  help="Debounce — condition must persist this long before an incident opens.")
        st.slider("Re-alert cooldown (s)", 5, 60, int(ecfg["cool"]), 5, key=f"cool_{sel}")
        if d["fork"]:
            st.slider("Forklift patrol speed (m/s)", 0.6, 2.5, float(ecfg["fork_v"]), 0.1, key=f"fork_v_{sel}")
        else:
            st.slider("Guarded-machine clearance (m)", 0.6, 2.5, float(ecfg["fork_v"]), 0.1,
                      key=f"fork_v_{sel}", disabled=True)
            st.caption("Static conveyor/robot cell — clearance uses the sidebar proximity threshold.")
        st.toggle("Camera online (approved feed)", value=ecfg["online"], key=f"online_{sel}")
        if st.button("📋 Copy these rules to all cameras", key="btn_copy_rules", use_container_width=True):
            src = read_cfg(sel)
            for cid in CAM_DEFS:
                if cid != sel:
                    st.session_state.eng.cfg[cid]["rules"] = dict(src["rules"])
                    st.session_state.eng.cfg[cid]["ppe_req"] = list(src["ppe_req"])
                    st.session_state.eng.cfg[cid]["dwell"] = src["dwell"]
                    st.session_state.eng.cfg[cid]["cool"] = src["cool"]
                    kv_set("cfg", st.session_state.eng.cfg)
            audit("config.copy_rules", f"rules propagated from {d['short']}", actor="supervisor")
            st.toast("Rules propagated to all cameras.", icon="📋")
    with zc3:
        st.markdown("**Live zone preview**")
        prev_cfg = read_cfg(sel)
        st.session_state.eng.cfg[sel] = prev_cfg
        prev = render_frame(st.session_state.eng, sel, 640, 360, read_opts())
        st.image(prev, use_container_width=True)
        st.caption(f"cfg hash `{cfg_hash(prev_cfg)}` — quoted in every report for reproducibility.")
    dc = default_cfg(sel)
    if any(abs(st.session_state.get(f"rz_{a}_{sel}", dc["rz"][i]) - dc["rz"][i]) > 0.05
           for i, a in enumerate("xywh")) or \
       any(abs(st.session_state.get(f"ppe_{a}_{sel}", dc["ppe"][i]) - dc["ppe"][i]) > 0.05
           for i, a in enumerate("xywh")):
        st.session_state.tech["zone"] = True
    st.markdown("---")
    st.markdown("**🎞️ Synthetic recorded-video library** *(procedurally generated · CC0 · licensed for any use)*")
    lib = []
    for name in list(SCENARIOS)[:4]:
        sc = SCENARIOS[name]
        expect = SUITE_EXPECT[name][0]
        lib.append([f"<b>{esc(name)}</b>", esc(sc["desc"]), "60 s loop", expect,
                    badge("loaded ▶", PAL["green"]) if st.session_state.get("sb_scenario") == name
                    else badge("available", PAL["muted"])])
    st.markdown(table_html(["Clip", "Content", "Length", "Expected outcome", "Status"], lib, 240),
                unsafe_allow_html=True)
    st.caption("Load a clip via **Recorded scenario** in the sidebar — it plays against your current zones. "
               "Then batch-test all six clips (incl. stress variants) in the Evaluation tab.")

# ============================ EVALUATION =====================================
with tab_eval:
    st.markdown("### 📊 Detection quality & processing latency")
    tp, fp, fn, prec, rec = live_stats()
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    eng = st.session_state.eng
    sim_hours = max(eng.t / 3600, 1 / 3600)
    live_fp = sum(eng.cams[c]["stats"]["fp"] for c in CAM_DEFS)
    mc = st.columns(6)
    for col, (lb, val, dl) in zip(mc, [
            ("Precision", f"{prec*100:.1f}%", f"TP {tp} · FP {fp}"),
            ("Recall", f"{rec*100:.1f}%", f"FN {fn}"),
            ("F1", f"{f1:.3f}", "event-level match"),
            ("False alerts / h", f"{live_fp/sim_hours:.1f}", "live sim clock"),
            ("p50 latency", f"{np.percentile(eng.lat,50):.0f} ms" if eng.lat else "—", "render+detect+rules"),
            ("p95 latency", f"{np.percentile(eng.lat,95):.0f} ms" if eng.lat else "—", f"{eng.fps:.1f} fps")]):
        col.metric(lb, val, dl)
    st.caption(f"Baseline includes prior shift (seeded): TP {SEED_TP} · FP {SEED_FP} · FN {SEED_FN}. "
               "Live counters below are computed against synthetic ground truth — every episode is known by construction.")
    per = {r: dict(tp=0, fp=0, fn=0) for r in RULES}
    for cid in CAM_DEFS:
        for r in RULES:
            for k in per[r]:
                per[r][k] += eng.cams[cid]["stats"]["per"][r][k]
    prow = []
    for r in RULES:
        s = per[r]
        p_ = s["tp"] / max(1, s["tp"] + s["fp"])
        r_ = s["tp"] / max(1, s["tp"] + s["fn"])
        prow.append([badge(RULES[r][0], RULES[r][3]), s["tp"], s["fp"], s["fn"],
                     f"{p_*100:.0f}%" if s["tp"] + s["fp"] else "—",
                     f"{r_*100:.0f}%" if s["tp"] + s["fn"] else "—"])
    ec1, ec2 = st.columns([1.2, 1])
    with ec1:
        st.markdown(table_html(["Rule", "TP", "FP", "FN", "Precision", "Recall"], prow, 220),
                    unsafe_allow_html=True)
    with ec2:
        fig = go.Figure()
        fig.add_bar(name="TP", x=[RULES[r][0] for r in RULES], y=[per[r]["tp"] for r in RULES],
                    marker_color=PAL["green"], text=[per[r]["tp"] for r in RULES], textposition="outside")
        fig.add_bar(name="FP", x=[RULES[r][0] for r in RULES], y=[per[r]["fp"] for r in RULES],
                    marker_color=PAL["red"], marker_pattern_shape="/",
                    text=[per[r]["fp"] for r in RULES], textposition="outside")
        fig.add_bar(name="FN", x=[RULES[r][0] for r in RULES], y=[per[r]["fn"] for r in RULES],
                    marker_color=PAL["amber"], marker_pattern_shape="x",
                    text=[per[r]["fn"] for r in RULES], textposition="outside")
        fig.update_layout(barmode="group", height=250, margin=dict(l=10, r=10, t=10, b=10),
                          paper_bgcolor="#101823", plot_bgcolor="#101823",
                          font=dict(color="#D8E1EA", size=11), legend=dict(orientation="h"),
                          xaxis=dict(gridcolor="#1B2735"), yaxis=dict(gridcolor="#1B2735"))
        st.plotly_chart(fig, use_container_width=True)
    with st.expander("Methodology — how these numbers are computed"):
        st.markdown(
            "- **Ground truth**: the synthetic engine knows every true violation episode (rule × track × time window).\n"
            "- **Matching**: a sealed incident is a **TP** if it overlaps a true episode with the same rule & track; otherwise **FP**. "
            "A true episode with no incident is an **FN**.\n"
            "- **Latency**: real wall-clock time of the full per-frame pipeline (render → detection gate → rules → encode), "
            "measured with `time.perf_counter`. Headless suite latency excludes rendering and is labelled separately.\n"
            "- **Determinism**: the batch suite uses fixed Δt and per-scenario seeds — identical inputs reproduce identical counts.\n"
            "- **Honesty**: this demo runs a deterministic synthetic perception engine so it is CPU-only and licence-clean. "
            "Production swaps in open-source detectors/pose behind the same rule interface — re-run this suite before any pilot.")
    st.markdown("---")
    st.markdown("**🧪 Recorded-video test suite** — six clips tested headlessly against "
                f"**{CAM_DEFS[st.session_state.get('sb_cam','cam2')]['short']}** with your current zones & thresholds.")
    if st.button("▶ Run test suite (≈2 s)", type="primary", key="btn_suite"):
        selc = st.session_state.get("sb_cam", "cam2")
        cur_cfg = read_cfg(selc)
        results = []
        prog = st.progress(0.0)
        for k, name in enumerate(SCENARIOS):
            se = Engine(seed=7000 + k, scenario=name)
            se.media = False
            se.active_cams = [selc]
            se.cfg[selc] = dict(cur_cfg)
            se._suite_thr = st.session_state.get("sb_conf", 0.55)
            se._suite_rel = st.session_state.get("sb_rel", 0.92)
            lats = []
            for _ in range(500):
                t0 = time.perf_counter()
                se.step(0.12)
                lats.append((time.perf_counter() - t0) * 1000)
            se.finalized = []
            s = se.cams[selc]["stats"]
            p_ = s["tp"] / max(1, s["tp"] + s["fp"])
            r_ = s["tp"] / max(1, s["tp"] + s["fn"])
            row = dict(scenario=name, tp=s["tp"], fp=s["fp"], fn=s["fn"],
                       precision=round(p_, 3), recall=round(r_, 3),
                       f1=round(2 * p_ * r_ / max(1e-9, p_ + r_), 3),
                       false_per_h=round(s["fp"] * 60, 1),
                       p95_ms=round(float(np.percentile(lats, 95)), 2),
                       rz=s["per"]["rz"]["tp"], ppe=s["per"]["ppe"]["tp"],
                       prox=s["per"]["prox"]["tp"], run=s["per"]["run"]["tp"])
            row["expected"] = SUITE_EXPECT[name][0]
            row["pass"] = "✔" if SUITE_EXPECT[name][1](row) else "✖"
            results.append(row)
            prog.progress((k + 1) / len(SCENARIOS))
        prog.empty()
        st.session_state.suite = pd.DataFrame(results)
        st.session_state.tech["suite"] = True
        audit("eval.suite", f"6 scenarios · cfg {cfg_hash(cur_cfg)} · seeds 7000-7005", actor="supervisor")
        st.toast("Test suite complete — regression expectations evaluated.", icon="🧪")
    if st.session_state.get("suite") is not None:
        df = st.session_state.suite
        passed = (df["pass"] == "✔").sum()
        st.markdown(f"**Regression expectations: {passed}/{len(df)} passed** · mean precision "
                    f"{df['precision'].mean()*100:.1f}% · mean recall {df['recall'].mean()*100:.1f}% · "
                    f"worst false-alert rate {df['false_per_h'].max():.1f}/h")
        sc1, sc2 = st.columns([1.5, 1])
        with sc1:
            fig = go.Figure()
            fig.add_bar(name="Precision", x=df["scenario"], y=df["precision"], marker_color=PAL["cyan"],
                        text=[f"{v*100:.0f}%" for v in df["precision"]], textposition="outside")
            fig.add_bar(name="Recall", x=df["scenario"], y=df["recall"], marker_color=PAL["amber"],
                        marker_pattern_shape="/", text=[f"{v*100:.0f}%" for v in df["recall"]],
                        textposition="outside")
            fig.update_layout(barmode="group", height=300, yaxis_range=[0, 1.15],
                              margin=dict(l=10, r=10, t=10, b=10), paper_bgcolor="#101823",
                              plot_bgcolor="#101823", font=dict(color="#D8E1EA", size=11),
                              legend=dict(orientation="h"), xaxis=dict(gridcolor="#1B2735"),
                              yaxis=dict(gridcolor="#1B2735", tickformat=".0%"))
            st.plotly_chart(fig, use_container_width=True)
        with sc2:
            fig2 = go.Figure()
            fig2.add_bar(x=df["scenario"], y=df["p95_ms"], marker_color=PAL["vis"],
                         text=[f"{v:.1f}" for v in df["p95_ms"]], textposition="outside")
            fig2.update_layout(height=300, margin=dict(l=10, r=10, t=10, b=10),
                               title=dict(text="Rule-engine p95 (ms, headless)", font=dict(size=12)),
                               paper_bgcolor="#101823", plot_bgcolor="#101823",
                               font=dict(color="#D8E1EA", size=11),
                               xaxis=dict(gridcolor="#1B2735"), yaxis=dict(gridcolor="#1B2735"))
            st.plotly_chart(fig2, use_container_width=True)
        srow = [[esc(r["scenario"]), r["tp"], r["fp"], r["fn"], f"{r['precision']*100:.0f}%",
                 f"{r['recall']*100:.0f}%", f"{r['false_per_h']:.1f}", f"{r['p95_ms']:.1f} ms",
                 esc(r["expected"]), badge(r["pass"], PAL["green"] if r["pass"] == "✔" else PAL["red"])]
                for _, r in df.iterrows()]
        st.markdown(table_html(["Scenario", "TP", "FP", "FN", "Prec", "Recall", "FP/h", "p95", "Expected", "Pass"],
                               srow, 260), unsafe_allow_html=True)
        st.download_button("⬇ Results CSV", data=df.to_csv(index=False).encode(),
                           file_name="aegis_eval_suite.csv", mime="text/csv", key="dl_suite",
                           on_click=_log_cb, args=("export.eval_csv", "6-scenario suite"))
        st.caption("Reproducible: fixed Δt=0.12 s · seeds 7000–7005 · your current zone config hash is embedded in the audit log.")

# ============================ REPORTS ========================================
with tab_reports:
    st.markdown("### 📑 Supervisor review reports")
    rc1, rc2 = st.columns([1, 2])
    period = rc1.selectbox("Reporting period", ["Last 24 h", "Last 7 days", "All time"], key="rp_period")
    signoff = rc2.text_input("Supervisor sign-off", value="S. Okafor — Shift Supervisor", key="rp_sign")
    cutoff = {"Last 24 h": datetime.now() - timedelta(hours=24),
              "Last 7 days": datetime.now() - timedelta(days=7),
              "All time": datetime(2000, 1, 1)}[period]
    rows = q("SELECT * FROM incidents WHERE wall >= ? ORDER BY wall DESC", (cutoff.isoformat(timespec="seconds"),))
    if rows:
        df = pd.DataFrame([{k: r[k] for k in ("id", "wall", "cam", "rule", "sev", "track", "dur", "status")} for r in rows])
        n_conf = sum(r["status"] == "Confirmed" for r in rows)
        n_false = sum(r["status"] == "False alert" for r in rows)
        n_pend = sum(r["status"] == "Pending" for r in rows)
        hp = n_conf / max(1, n_conf + n_false)
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Incidents", len(rows)); m2.metric("Confirmed", n_conf)
        m3.metric("False alerts", n_false); m4.metric("Pending review", n_pend)
        m5.metric("Human-verified precision", f"{hp*100:.0f}%")
        fc1, fc2 = st.columns([1.4, 1])
        with fc1:
            byrule = df.groupby("rule").size()
            fig = go.Figure(go.Bar(
                x=[RULES[r][0] for r in byrule.index], y=byrule.values,
                marker_color=[RULES[r][3] for r in byrule.index],
                text=byrule.values, textposition="outside"))
            fig.update_layout(height=260, margin=dict(l=10, r=10, t=10, b=10),
                              paper_bgcolor="#101823", plot_bgcolor="#101823",
                              font=dict(color="#D8E1EA", size=11),
                              xaxis=dict(gridcolor="#1B2735"), yaxis=dict(gridcolor="#1B2735"))
            st.plotly_chart(fig, use_container_width=True)
        with fc2:
            bystat = df.groupby("status").size()
            fig = go.Figure(go.Pie(labels=bystat.index, values=bystat.values, hole=0.62,
                                   marker=dict(colors=[STATUS_COLOR.get(s, PAL["muted"]) for s in bystat.index]),
                                   textinfo="label+percent"))
            fig.update_layout(height=260, margin=dict(l=10, r=10, t=10, b=10),
                              paper_bgcolor="#101823", font=dict(color="#D8E1EA", size=11),
                              showlegend=False)
            st.plotly_chart(fig, use_container_width=True)

        def build_report():
            eng = st.session_state.eng
            ch = cfg_hash(read_cfg(st.session_state.get("sb_cam", "cam2")))
            lines = [f"# AEGIS·SITE — Supervisor Safety Review ({period})",
                     f"Generated {now_iso()} · config `{ch}` · seed {eng.seed} · synthetic CC0 footage",
                     "", "## Summary",
                     f"- Incidents: **{len(rows)}** · Confirmed: **{n_conf}** · False alerts: **{n_false}** · Pending: **{n_pend}**",
                     f"- Human-verified precision: **{hp*100:.0f}%** (reviewed decisions only)",
                     f"- Cameras: Loading Dock, Aisle B, Packing Line · rules: restricted-zone, PPE, proximity, motion anomaly",
                     "", "## Incident register",
                     "| ID | When | Camera | Rule | Severity | Track | Dwell | Status |",
                     "|---|---|---|---|---|---|---|---|"]
            for r in rows[:25]:
                lines.append(f"| {r['id']} | {r['wall']} | {r['cam']} | {RULES[r['rule']][0]} | {r['sev']} | "
                             f"{r['track']} | {r['dur']:.1f}s | {r['status']} |")
            lines += ["", "## Required human actions",
                      "1. Review every **Pending** incident against its clip before any workplace action.",
                      "2. Verify zone signage & floor marking where breaches repeat.",
                      "3. Re-train crews on PPE where compliance dips — coaching, never automated discipline.",
                      "", "## Governance statement",
                      "No facial recognition or identity resolution is performed. Tracks are anonymous, shift-scoped IDs. "
                      "No productivity scoring. No automated disciplinary decisions — this report supports human judgement only. "
                      f"Evidence retention: {kv_get('retention', 14)} days. Privacy masking active on all feeds.",
                      "", f"**Sign-off:** {signoff}", f"**Date:** {datetime.now():%Y-%m-%d}"]
            md = "\n".join(lines)
            body = "".join(f"<tr><td>{esc(r['id'])}</td><td>{esc(r['wall'])}</td><td>{esc(r['cam'])}</td>"
                           f"<td>{esc(RULES[r['rule']][0])}</td><td style='color:{SEV_COLOR[r['sev']]}'>{esc(r['sev'])}</td>"
                           f"<td>{esc(r['track'])}</td><td>{r['dur']:.1f}s</td><td>{esc(r['status'])}</td></tr>"
                           for r in rows[:25])
            htmlrep = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>AEGIS·SITE Report</title>
<style>body{{background:#0B0F14;color:#E7EDF4;font-family:Segoe UI,sans-serif;max-width:900px;margin:30px auto;padding:0 20px}}
h1{{color:#FFB020}} .hz{{height:8px;background:repeating-linear-gradient(45deg,#FFB020 0 14px,#131313 14px 28px);border-radius:4px}}
table{{border-collapse:collapse;width:100%;font-size:13px}} th{{background:#141E2A;color:#FFB020;text-align:left;padding:8px}}
td{{border-bottom:1px solid #22303F;padding:7px}} .gov{{background:#0E1A15;border:1px solid #1F3A2E;border-radius:10px;padding:14px;font-size:13px}}</style></head><body>
<div class="hz"></div><h1>🦺 AEGIS·SITE — Supervisor Safety Review</h1>
<p>{esc(period)} · generated {now_iso()} · synthetic CC0 footage · config {ch}</p>
<p><b>{len(rows)}</b> incidents · <b>{n_conf}</b> confirmed · <b>{n_false}</b> false alerts · <b>{n_pend}</b> pending ·
human-verified precision <b>{hp*100:.0f}%</b></p>
<table><tr><th>ID</th><th>When</th><th>Camera</th><th>Rule</th><th>Severity</th><th>Track</th><th>Dwell</th><th>Status</th></tr>{body}</table>
<h2>Governance</h2><div class="gov">No facial recognition · no identity resolution · no productivity scoring ·
no automated disciplinary decisions. Anonymous shift-scoped tracks only. Retention {kv_get('retention',14)} days.
Every action requires human review.</div>
<p><b>Sign-off:</b> {esc(signoff)} · {datetime.now():%Y-%m-%d}</p><div class="hz"></div></body></html>"""
            return md, htmlrep

        md_rep, html_rep = build_report()
        bc1, bc2, bc3 = st.columns([1, 1, 2])
        bc1.download_button("⬇ Report (Markdown)", data=md_rep.encode(), file_name="aegis_supervisor_report.md",
                            mime="text/markdown", type="primary", key="dl_md", use_container_width=True,
                            on_click=_log_cb, args=("export.report_md", period))
        bc2.download_button("⬇ Report (HTML)", data=html_rep.encode(), file_name="aegis_supervisor_report.html",
                            mime="text/html", key="dl_html", use_container_width=True,
                            on_click=_log_cb, args=("export.report_html", period))
        if bc3.button("✅ Mark report generated (walkthrough)", key="btn_rep_flag", use_container_width=True):
            st.session_state.tech["report"] = True
            audit("report.generated", f"{period} · {len(rows)} incidents", actor=signoff)
            st.toast("Supervisor report logged in the audit trail.", icon="📑")
        with st.expander("Preview report"):
            st.markdown(md_rep)
    else:
        st.info("No incidents in this period yet — the live simulation will produce evidence shortly.")

# ============================ PRIVACY & GOVERNANCE ===========================
with tab_gov:
    st.markdown("### 🛡️ Privacy, retention & governance")
    gc1, gc2 = st.columns([1.2, 1], gap="medium")
    with gc1:
        st.markdown("**Privacy masking — live before / after**")
        eng = st.session_state.eng
        selc = st.session_state.get("sb_cam", "cam2")
        o_none = {**read_opts(), "privacy": "none", "cinematic": False}
        o_sil = {**read_opts(), "privacy": "silhouette", "cinematic": False}
        b1, b2 = st.columns(2)
        b1.image(render_frame(eng, selc, 440, 248, o_none), caption="Mannequin baseline (faces never rendered)",
                 use_container_width=True)
        b2.image(render_frame(eng, selc, 440, 248, o_sil), caption="Full silhouette — strongest masking",
                 use_container_width=True)
        st.caption("Heads are featureless by construction; blur and silhouette modes add defence-in-depth. "
                   "Track IDs are random, shift-scoped, and never linked to people.")
        st.markdown("**What this platform never does**")
        for icon, txt in [("🚫", "Facial recognition or any biometric identification"),
                          ("🚫", "Employee productivity scoring or ranking"),
                          ("🚫", "Automated disciplinary decisions — humans decide, always"),
                          ("🚫", "Processing unapproved cameras or off-site footage")]:
            st.markdown(f'<div class="never"><span style="font-size:1.1rem">{icon}</span><span>{esc(txt)}</span></div>',
                        unsafe_allow_html=True)
        with st.expander("Model & data transparency · production architecture"):
            st.markdown(
                "**This demo build** uses a deterministic synthetic perception engine (OpenCV rendering, "
                "procedural CC0 footage) so it runs CPU-only, offline, with zero API keys and clean licensing.\n\n"
                "**Production path** keeps the identical rule/evidence interface and swaps in open-source models: "
                "object detection (e.g. YOLO / RT-DETR), pose estimation (e.g. RTMPose), with the FastAPI + PostgreSQL + "
                "React worker pipeline. Re-run the evaluation suite and a supervised pilot with safety officers "
                "before any real deployment.\n\n**Event schema is portable** — the SQLite schema below maps 1:1 to PostgreSQL:")
            st.code("""CREATE TABLE incidents(
  id TEXT PRIMARY KEY, wall TEXT, cam TEXT, rule TEXT, sev TEXT,
  track TEXT, dur REAL, status TEXT, reviewer TEXT, note TEXT,
  gt INTEGER, meta TEXT, snap BLOB, clip BLOB);
CREATE TABLE audit(ts TEXT, actor TEXT, action TEXT, detail TEXT);
CREATE TABLE kv(k TEXT PRIMARY KEY, v TEXT);""", language="sql")
        with st.expander("Open-source licence inventory"):
            lic = [["Streamlit", "Apache-2.0", "application shell"], ["NumPy", "BSD-3", "numerics"],
                   ["pandas", "BSD-3", "tables & CSV"], ["OpenCV (headless)", "Apache-2.0", "rendering, blur, video encode"],
                   ["Plotly", "MIT", "evaluation charts"], ["Pillow", "MIT-CMU", "JPEG/GIF encoding"],
                   ["Synthetic footage", "CC0 (generated)", "all video, snapshots, clips"]]
            st.markdown(table_html(["Component", "Licence", "Use"], lic, 220), unsafe_allow_html=True)
    with gc2:
        st.markdown("**Retention & storage controls**")
        ret = st.slider("Evidence retention (days)", 1, 90, int(kv_get("retention", 14)), key="ret_days")
        if ret != kv_get("retention", 14):
            kv_set("retention", ret)
            audit("governance.retention", f"retention set to {ret} days", actor="supervisor")
        n_inc = q("SELECT COUNT(*) c FROM incidents")[0]["c"]
        media_b = q("SELECT COALESCE(SUM(LENGTH(snap)+LENGTH(clip)),0) b FROM incidents")[0]["b"]
        db_b = os.path.getsize(DB_PATH) if os.path.exists(DB_PATH) else 0
        s1, s2, s3 = st.columns(3)
        s1.metric("Incidents stored", n_inc)
        s2.metric("Evidence media", f"{media_b/1e6:.1f} MB")
        s3.metric("Database", f"{db_b/1e6:.1f} MB")
        pc1, pc2 = st.columns(2)
        if pc1.button(f"🧹 Purge older than {ret} days", key="btn_purge", use_container_width=True):
            cutoff = (datetime.now() - timedelta(days=ret)).isoformat(timespec="seconds")
            old = q("SELECT COUNT(*) c FROM incidents WHERE wall < ?", (cutoff,))[0]["c"]
            ex("DELETE FROM incidents WHERE wall < ?", (cutoff,))
            audit("governance.purge", f"{old} incidents older than {ret} days deleted", actor="supervisor")
            st.toast(f"Purged {old} incident(s) past retention.", icon="🧹")
        if pc2.button("🕶 Strip all evidence media", key="btn_strip", use_container_width=True):
            ex("UPDATE incidents SET snap=NULL, clip=NULL")
            audit("governance.strip_media", "all snapshots & clips removed; anonymized metadata kept", actor="supervisor")
            st.toast("Media stripped — anonymized metadata retained.", icon="🕶")
        st.caption("Deletions are logged below. Track IDs contain no identity; metadata is limited to zone, rule, "
                   "distance, confidence and timing.")
        st.markdown("**Access & action audit trail**")
        arows = q("SELECT * FROM audit ORDER BY ts DESC LIMIT 60")
        st.markdown(table_html(["When", "Actor", "Action", "Detail"],
                               [[esc(a["ts"]), esc(a["actor"]), badge(a["action"], PAL["cyan"]), esc(a["detail"])]
                                for a in arows], 260), unsafe_allow_html=True)
        if arows:
            st.download_button("⬇ Audit CSV", data=pd.DataFrame(arows).to_csv(index=False).encode(),
                               file_name="aegis_audit.csv", mime="text/csv", key="dl_audit",
                               on_click=_log_cb, args=("export.audit_csv", f"{len(arows)} entries"))
        with st.expander("Reproducibility"):
            eng = st.session_state.eng
            st.markdown(f"- Live seed: `{eng.seed}` · scenario: `{eng.scenario}`\n"
                        f"- Selected-camera config hash: `{cfg_hash(read_cfg(st.session_state.get('sb_cam','cam2')))}`\n"
                        "- Batch suite: fixed Δt, seeds 7000–7005 → identical counts on every run\n"
                        "- Config, retention and seed persist in SQLite across restarts\n"
                        "- Reset all defaults (sidebar) restores the reference configuration")

# ----------------------------------------------------------------------------
# Persist config changes (only on change) + footer
# ----------------------------------------------------------------------------
sel = st.session_state.get("sb_cam", "cam2")
cur = read_cfg(sel)
h = cfg_hash(cur)
if st.session_state._saved_hash.get(sel) != h:
    if st.session_state._saved_hash.get(sel) is not None:
        audit("config.update", f"{CAM_DEFS[sel]['short']} → cfg {h}", actor="supervisor")
    st.session_state.eng.cfg[sel] = cur
    kv_set("cfg", st.session_state.eng.cfg)
    st.session_state._saved_hash[sel] = h

st.markdown(
    '<div style="margin-top:26px;padding:14px 16px;border:1px solid #22303F;border-radius:12px;'
    'background:linear-gradient(120deg,#0E141C,#131A26);display:flex;flex-wrap:wrap;gap:14px;align-items:center;'
    'font-size:.74rem;color:#93A1B0">'
    '<b style="color:#FFB020">AEGIS·SITE</b>'
    '<span>Synthetic CC0 footage · CPU-only · no API keys</span>'
    '<span>🔒 No identity · no productivity scoring · human review required</span>'
    '<span>💼 Per-camera subscriptions · Growth tier demo (3 seats)</span>'
    '<span style="margin-left:auto" class="mono">Streamlit + OpenCV + SQLite · single-file build</span></div>',
    unsafe_allow_html=True)