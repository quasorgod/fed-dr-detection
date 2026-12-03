"""RetinaNode — the hospital-side app.

    python -m app.server                 # http://127.0.0.1:8000
    FEDDR_CHECKPOINT=checkpoints/global_final.pt FEDDR_HOSPITAL="Node 1 · City Eye Hospital" python -m app.server

Doctor side: screen fundus photos, keep a local worklist, print referral reports.
Federation side: this node's training stats, rounds, and exactly what leaves the hospital.
All images and records stay in FEDDR_DATA on this PC.
"""
from __future__ import annotations

import html
import json
import os
import time

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.imaging import REFER_FROM
from app.store import Store
from common.preprocess import CLASS_NAMES

HERE = os.path.dirname(os.path.abspath(__file__))
CKPT = os.environ.get("FEDDR_CHECKPOINT", "checkpoints/global_final.pt")
DATA = os.environ.get("FEDDR_DATA", "app_data")
HOSPITAL = os.environ.get("FEDDR_HOSPITAL", "Hospital node 1")
NODE = os.environ.get("FEDDR_NODE", "node_1")
DEMO = os.environ.get("FEDDR_DEMO", "") == "1"  # public demo: warn users, data is not kept
FED_JSON = os.environ.get("FEDDR_DASHBOARD", os.path.join(HERE, "data", "federation.json"))
MAX_BYTES = 25 * 1024 * 1024

app = FastAPI(title="RetinaNode", docs_url=None, redoc_url=None)


def _make_grader():
    """onnx (no PyTorch, ~100 MB RAM) when available, else the PyTorch grader."""
    onnx_path = os.environ.get("FEDDR_ONNX", os.path.splitext(CKPT)[0] + ".onnx")
    backend = os.environ.get("FEDDR_BACKEND", "auto")
    if backend in ("auto", "onnx") and os.path.exists(onnx_path):
        try:
            from app.onnx_grader import OnnxGrader
            return OnnxGrader(onnx_path)
        except ImportError:
            if backend == "onnx":
                raise
    from app.inference import Grader
    return Grader(CKPT)


grader = _make_grader()
store = Store(DATA)
MODEL_VERSION = (os.path.basename(os.path.dirname(grader.checkpoint)) + "/" + os.path.basename(grader.checkpoint)
                 if grader.checkpoint else "untrained demo weights")


def _save_jpg(path: str, rgb: np.ndarray):
    cv2.imwrite(path, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])


@app.get("/api/info")
def info():
    return {"hospital": HOSPITAL, "node": NODE, "model_version": MODEL_VERSION,
            "demo_model": grader.demo, "classes": CLASS_NAMES, "refer_from": REFER_FROM,
            "stats": store.stats()}


@app.post("/api/screen")
async def screen(file: UploadFile = File(...), patient_id: str = Form(...),
                 patient_name: str = Form(""), age: str = Form(""), eye: str = Form("")):
    raw = await file.read()
    if len(raw) > MAX_BYTES:
        raise HTTPException(413, "Image is larger than 25 MB.")
    bgr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise HTTPException(400, "This file isn't an image we can read. Use JPG or PNG.")
    if not patient_id.strip():
        raise HTTPException(400, "Enter a patient ID.")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    t0 = time.time()
    quality = grader.quality(rgb)
    res = grader.grade(rgb)
    disp = grader.display_image(rgb)
    rec = {k: v for k, v in res.items() if not k.startswith("_")}
    rec.update(patient_id=patient_id.strip(), patient_name=patient_name.strip() or None,
               age=int(age) if age.strip().isdigit() else None, eye=eye or None,
               filename=file.filename, quality=quality, model_version=MODEL_VERSION)
    sid = store.add(rec)
    _save_jpg(store.image_path(sid, "fundus"), disp)
    _save_jpg(store.image_path(sid, "heatmap"), grader.heatmap_overlay(disp, res["_cam"]))
    _save_jpg(store.image_path(sid, "processed"), res["_pre"])
    out = store.get(sid)
    out["seconds"] = round(time.time() - t0, 2)
    return out


@app.get("/api/screenings")
def screenings(refer: bool = False, q: str = ""):
    return {"items": store.list(refer, q), "stats": store.stats()}


@app.get("/api/screenings/{sid}")
def screening(sid: int):
    r = store.get(sid)
    if not r:
        raise HTTPException(404, "No screening with that number.")
    return r


@app.get("/api/screenings/{sid}/{kind}.jpg")
def screening_image(sid: int, kind: str):
    if kind not in ("fundus", "heatmap", "processed"):
        raise HTTPException(404)
    p = store.image_path(sid, kind)
    if not os.path.exists(p):
        raise HTTPException(404)
    return FileResponse(p, media_type="image/jpeg")


@app.get("/api/federation")
def federation():
    if not os.path.exists(FED_JSON):
        raise HTTPException(404, "No training results yet. Run app/build_dashboard.py.")
    with open(FED_JSON) as f:
        d = json.load(f)
    d["this_node"] = NODE
    return JSONResponse(d)


@app.get("/api/federation/{name}.png")
def federation_image(name: str):
    p = os.path.join(os.path.dirname(FED_JSON), f"{os.path.basename(name)}.png")
    if not os.path.exists(p):
        raise HTTPException(404)
    return FileResponse(p, media_type="image/png")


# ---------------------------------------------------------------- printable report
@app.get("/report/{sid}", response_class=HTMLResponse)
def report(sid: int):
    r = store.get(sid)
    if not r:
        raise HTTPException(404, "No screening with that number.")
    e = html.escape
    when = time.strftime("%d %b %Y, %H:%M", time.localtime(r["created_at"]))
    bars = "".join(
        f'<tr><td>{g}. {e(n)}</td><td class="bar"><span style="width:{p * 100:.1f}%"></span></td>'
        f'<td class="num">{p * 100:.1f}%</td></tr>' for g, (n, p) in enumerate(zip(CLASS_NAMES, r["probs"])))
    qual = "".join(f'<li class="{"ok" if q["ok"] else "warn"}">{e(q["name"])}: {e(q["detail"])}</li>'
                   for q in r["quality"])
    eye = {"R": "Right eye", "L": "Left eye"}.get(r["eye"] or "", "Eye not recorded")
    verdict = ("Refer to an ophthalmologist" if r["refer"] else "No referral needed. Rescreen in 12 months.")
    page = REPORT_HTML.format(
        hospital=e(HOSPITAL), sid=sid, when=when, pid=e(r["patient_id"]),
        name=e(r["patient_name"] or "—"), age=r["age"] or "—", eye=eye,
        grade=r["grade"], grade_name=e(r["grade_name"]), conf=r["confidence"] * 100,
        verdict=verdict, vclass="refer" if r["refer"] else "clear",
        referp=r["refer_probability"] * 100, bars=bars, qual=qual,
        model=e(r["model_version"] or ""))
    return HTMLResponse(page)


REPORT_HTML = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<title>Screening report #{sid}</title><link rel="stylesheet" href="/static/report.css"><link rel="icon" href="data:,"></head>
<body><main class="sheet">
<header><div><h1>Diabetic retinopathy screening</h1><p>{hospital}</p></div>
<div class="meta">Report #{sid}<br>{when}</div></header>
<section class="patient"><dl>
<div><dt>Patient ID</dt><dd>{pid}</dd></div><div><dt>Name</dt><dd>{name}</dd></div>
<div><dt>Age</dt><dd>{age}</dd></div><div><dt>Eye</dt><dd>{eye}</dd></div></dl></section>
<section class="verdict {vclass}"><p class="grade">Grade {grade} · {grade_name}</p>
<p class="action">{verdict}</p>
<p class="small">Model confidence {conf:.0f}% · probability of referable DR (grade 2–4) {referp:.0f}%. Referral follows the combined grade 2–4 probability.</p></section>
<section class="images"><figure><img src="/api/screenings/{sid}/fundus.jpg" alt="Fundus photo"><figcaption>Fundus photo</figcaption></figure>
<figure><img src="/api/screenings/{sid}/heatmap.jpg" alt="Regions that drove the grade"><figcaption>Regions that drove the grade</figcaption></figure></section>
<section><h2>Grade probabilities</h2><table class="probs">{bars}</table></section>
<section><h2>Image quality</h2><ul class="quality">{qual}</ul></section>
<footer><p>AI-assisted screening, not a diagnosis. A qualified clinician must confirm the grade before treatment decisions.
Grading scale: International Clinical DR Severity Scale (0–4). Referable DR = grade 2 or higher.</p>
<p>Model: {model}. Trained by privacy-preserving federated learning; no patient images left any hospital.</p>
<p class="sign">Reviewed by: ______________________ &nbsp; Date: __________</p></footer>
<button class="print" onclick="window.print()">Print or save as PDF</button>
</main></body></html>"""


app.mount("/static", StaticFiles(directory=os.path.join(HERE, "static")), name="static")


@app.get("/", response_class=HTMLResponse)
def index():
    with open(os.path.join(HERE, "static", "index.html")) as f:
        page = f.read()
    if DEMO:
        banner = ('<div style="background:#FFF4D6;color:#5A4300;padding:8px 16px;font:14px/1.4 sans-serif;'
                  'text-align:center;border-bottom:1px solid #E8D49A">Public research demo. Do not upload real '
                  'patient photos. Uploads are visible to other visitors and deleted when the demo restarts. '
                  'Not a medical device.</div>')
        page = page.replace("<body>", "<body>" + banner, 1)
    return page


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=os.environ.get("FEDDR_HOST", "127.0.0.1"),
                port=int(os.environ.get("PORT") or os.environ.get("FEDDR_PORT", "8000")))  # PORT: set by Render
