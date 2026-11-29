"""
BirdSpot Backend + Frontend  (Option 3: phone-relay workflow)
=============================================================
Now returns:
  - the user's captured photo with the YOLO bounding box drawn on it
  - a high-quality upscaled crop of the detected bird (fed to the classifier)
  - species name, confidence, Wikipedia facts + stock photo

Routes:
  GET  /            -> BirdSpot HTML web app (glasses)
  GET  /upload      -> mobile upload page (phone)
  POST /upload      -> receive photo, run pipeline, cache latest
  GET  /latest      -> latest result (polled by glasses)
  POST /identify    -> same pipeline, returns result inline
  GET  /health      -> JSON health check
"""

import base64
import io
import os
import re
import time
import traceback

import requests
import wikipedia
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from PIL import Image, ImageDraw, ImageFont

from ultralytics import YOLO
from transformers import pipeline

# ---------- Config ----------
YOLO_MODEL    = "yolov8n.pt"
SPECIES_MODEL = "dennisjooo/Birds-Classifier-EfficientNetB2"
BIRD_CLASS_ID = 14
DETECT_CONF   = 0.35
CROP_UPSCALE  = 384          # feed this size to the classifier (bigger = sharper zoom)
CROP_PAD_PCT  = 0.15         # 15% padding around the detected box
ANNOT_MAX_W   = 900          # max width of annotated photo we send back
PORT          = 8000
HTML_FILE     = "bird-id-glasses.html"
HERE          = os.path.dirname(os.path.abspath(__file__))

# ---------- Load models once ----------
print("Loading YOLO…")
yolo = YOLO(YOLO_MODEL)
print("Loading species classifier…")
clf = pipeline("image-classification", model=SPECIES_MODEL)
print("Ready.")

app = Flask(__name__)
CORS(app)

latest_result = {"ts": 0, "result": None}


# ---------- Helpers ----------
def pil_to_b64(pil_img, quality=82, max_w=None):
    """Encode a PIL image to a data-URL string (JPEG)."""
    if max_w and pil_img.width > max_w:
        h = int(pil_img.height * (max_w / pil_img.width))
        pil_img = pil_img.resize((max_w, h), Image.LANCZOS)
    buf = io.BytesIO()
    pil_img.convert("RGB").save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def draw_box(pil_img, xyxy, label):
    """Draw a green bounding box + label on a copy of the image."""
    img = pil_img.copy()
    d = ImageDraw.Draw(img)
    x1, y1, x2, y2 = xyxy
    # thickness scales with image size
    thick = max(3, int(min(img.width, img.height) * 0.006))
    for i in range(thick):
        d.rectangle([x1 - i, y1 - i, x2 + i, y2 + i], outline=(124, 249, 193))
    # label background
    try:
        font = ImageFont.truetype("arial.ttf", max(14, int(img.width * 0.025)))
    except Exception:
        font = ImageFont.load_default()
    tw = d.textlength(label, font=font)
    th = font.size + 6
    d.rectangle([x1, max(0, y1 - th), x1 + tw + 10, y1], fill=(124, 249, 193))
    d.text((x1 + 5, max(0, y1 - th) + 2), label, fill=(0, 0, 0), font=font)
    return img


def zoom_crop(pil_img, xyxy, pad_pct=CROP_PAD_PCT, target=CROP_UPSCALE):
    """Crop with padding, then upscale to `target` on the long side."""
    x1, y1, x2, y2 = xyxy
    w, h = x2 - x1, y2 - y1
    px, py = int(w * pad_pct), int(h * pad_pct)
    cx1 = max(0, x1 - px); cy1 = max(0, y1 - py)
    cx2 = min(pil_img.width,  x2 + px); cy2 = min(pil_img.height, y2 + py)
    crop = pil_img.crop((cx1, cy1, cx2, cy2))
    # upscale (Lanczos preserves detail well vs. bilinear)
    long_side = max(crop.width, crop.height)
    if long_side < target:
        scale = target / long_side
        crop = crop.resize((int(crop.width * scale), int(crop.height * scale)),
                           Image.LANCZOS)
    return crop


def fetch_wiki(species_name):
    try:
        hits = wikipedia.search(species_name + " bird", results=3) \
               or wikipedia.search(species_name, results=3)
        if not hits:
            return ([], None)
        page = wikipedia.page(hits[0], auto_suggest=False, redirect=True)
        summary = wikipedia.summary(page.title, sentences=5, auto_suggest=False)
        sentences = re.split(r"(?<=[.!?])\s+", summary)
        facts = [s.strip() for s in sentences if len(s.strip()) > 15][:5]
        photo_url = None
        try:
            api = ("https://en.wikipedia.org/w/api.php"
                   "?action=query&format=json&prop=pageimages"
                   f"&titles={requests.utils.quote(page.title)}"
                   "&piprop=thumbnail&pithumbsize=400")
            j = requests.get(api, timeout=6).json()
            pg = next(iter(j["query"]["pages"].values()))
            photo_url = pg.get("thumbnail", {}).get("source")
        except Exception:
            pass
        return (facts, photo_url)
    except Exception as e:
        return ([f"(Wikipedia lookup failed: {e})"], None)


# ---------- Pipeline ----------
def run_pipeline(pil_image):
    res = yolo(pil_image, verbose=False)[0]
    birds = [b for b in res.boxes
             if int(b.cls[0]) == BIRD_CLASS_ID
             and float(b.conf[0]) >= DETECT_CONF]

    if not birds:
        return {
            "name": "No bird detected",
            "sciName": "",
            "confidence": 0,
            "facts": ["Try again — get closer or center the bird in view."],
            "photoUrl": None,
            "capturedUrl": pil_to_b64(pil_image, max_w=ANNOT_MAX_W),
            "zoomUrl": None,
        }

    box = max(birds, key=lambda b: float(b.conf[0]))
    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
    det_conf = float(box.conf[0])

    # Zoomed crop for classifier
    crop = zoom_crop(pil_image, (x1, y1, x2, y2))
    preds = clf(crop)
    top = preds[0]
    species = top["label"].replace("_", " ").strip()
    confidence = round(float(top["score"]) * 100, 1)

    # Annotated original with bounding box
    annotated = draw_box(pil_image, (x1, y1, x2, y2),
                         f"Bird {int(det_conf * 100)}%")

    facts, photo_url = fetch_wiki(species)

    return {
        "name": species,
        "sciName": "",
        "confidence": confidence,
        "facts": facts or ["No description available."],
        "photoUrl": photo_url,                                       # Wikipedia stock
        "capturedUrl": pil_to_b64(annotated, max_w=ANNOT_MAX_W),     # your photo + box
        "zoomUrl": pil_to_b64(crop, max_w=400),                      # what the model saw
        "alternates": [
            {"name": p["label"].replace("_", " "),
             "confidence": round(float(p["score"]) * 100, 1)}
            for p in preds[1:4]
        ],
    }


# ---------- Routes ----------
@app.route("/", methods=["GET"])
def index():
    return send_from_directory(HERE, HTML_FILE)


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


@app.route("/latest", methods=["GET"])
def latest():
    return jsonify(latest_result)


UPLOAD_PAGE = """<!doctype html><html><head>
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>BirdSpot Upload</title>
<style>
  body{font-family:-apple-system,system-ui,sans-serif;background:#0f1114;color:#f5f5f5;
       margin:0;padding:24px;min-height:100vh;box-sizing:border-box}
  h1{color:#7cf9c1;margin-top:0}
  .card{background:#1b1e22;border-radius:14px;padding:20px;margin-bottom:16px}
  input[type=file]{width:100%;padding:14px;background:#0f1114;color:#fff;
       border:1px dashed #7cf9c1;border-radius:10px;margin:12px 0}
  button{width:100%;padding:16px;background:#7cf9c1;color:#000;border:0;
       border-radius:10px;font-size:16px;font-weight:700}
  #result{margin-top:16px}
  #result img{max-width:100%;border-radius:10px;margin:8px 0}
  .name{font-size:22px;font-weight:700;color:#7cf9c1}
  .sci{color:#9aa0a6;font-style:italic}
  ul{padding-left:18px}
  .step{color:#9aa0a6;font-size:14px;line-height:1.5}
  .row{display:flex;gap:8px}
  .row img{flex:1;width:50%}
</style></head><body>
<h1>🐦 BirdSpot Upload</h1>
<div class="card">
  <div class="step">
    1. Take photo with glasses shutter<br>
    2. Wait for it to sync to Meta AI app<br>
    3. Save to phone photos, then upload here:
  </div>
  <form id="f">
    <input type="file" accept="image/*" name="file" id="file" required>
    <button type="submit">Identify Bird</button>
  </form>
</div>
<div id="result"></div>
<script>
const f = document.getElementById('f');
const out = document.getElementById('result');
f.addEventListener('submit', async e => {
  e.preventDefault();
  const file = document.getElementById('file').files[0];
  if(!file) return;
  out.innerHTML = '<div class="card">Identifying…</div>';
  const fd = new FormData(); fd.append('file', file);
  try {
    const r = await fetch('/upload', {method:'POST', body: fd,
      headers:{'ngrok-skip-browser-warning':'true'}});
    const j = await r.json();
    out.innerHTML = `<div class="card">
      <div class="name">${j.name}</div>
      <div class="sci">${j.sciName||''}</div>
      <div>${j.confidence ? j.confidence + '% match' : ''}</div>
      ${j.capturedUrl ? '<img src="'+j.capturedUrl+'">' : ''}
      ${j.zoomUrl ? '<div class="step">What the model saw:</div><img src="'+j.zoomUrl+'" style="max-width:200px">' : ''}
      <ul>${(j.facts||[]).map(x=>'<li>'+x+'</li>').join('')}</ul>
      <div class="step">✓ Sent to your glasses.</div>
    </div>`;
  } catch(err){ out.innerHTML = '<div class="card">Error: '+err+'</div>'; }
});
</script></body></html>"""


@app.route("/upload", methods=["GET"])
def upload_page():
    return UPLOAD_PAGE


@app.route("/upload", methods=["POST"])
def upload_photo():
    global latest_result
    try:
        if "file" not in request.files:
            return jsonify({"error": "missing 'file' field"}), 400
        img = Image.open(request.files["file"].stream).convert("RGB")
        result = run_pipeline(img)
        latest_result = {"ts": int(time.time() * 1000), "result": result}
        return jsonify(result)
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route("/identify", methods=["POST"])
def identify():
    try:
        if "file" not in request.files:
            return jsonify({"error": "missing 'file' field"}), 400
        img = Image.open(request.files["file"].stream).convert("RGB")
        return jsonify(run_pipeline(img))
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=PORT, debug=False)
