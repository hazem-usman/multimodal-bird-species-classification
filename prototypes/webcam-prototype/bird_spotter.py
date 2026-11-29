"""
BirdSpot Desktop
================
Live webcam bird identifier for Windows / CPU.

Pipeline:
  1. OpenCV grabs webcam frames.
  2. YOLOv8n detects the COCO "bird" class in each frame.
  3. When a bird is stable for N frames, we crop it and run a
     Hugging Face bird species classifier (EfficientNet, 525 species).
  4. The species name is used to fetch a Wikipedia summary + thumbnail
     for the "ecological facts" panel.
  5. Tkinter shows: [live camera | last capture + facts].

First run downloads ~200 MB of model weights automatically, then it
works offline (except Wikipedia lookups).

Install once:
    pip install opencv-python ultralytics transformers torch pillow wikipedia requests

Run:
    python bird_spotter.py
"""

import io
import threading
import time
import tkinter as tk
from tkinter import ttk
from queue import Queue, Empty

import cv2
import numpy as np
import requests
import wikipedia
from PIL import Image, ImageTk

# Heavy ML imports — loaded lazily in a background thread so the UI opens fast.
YOLO = None
hf_pipeline = None


# ------------------------- Config ---------------------------------------------

CAMERA_INDEX      = 0        # change if you have multiple webcams
DETECT_CONF       = 0.55     # YOLO bird confidence threshold
STABLE_FRAMES     = 4        # frames of continuous detection before we capture
COOLDOWN_SEC      = 6.0      # min seconds between captures
FRAME_WIDTH       = 640
FRAME_HEIGHT      = 480
DISPLAY_WIDTH     = 520      # left panel width in the UI
CAPTURE_WIDTH     = 260      # right panel photo width

YOLO_MODEL_NAME   = "yolov8n.pt"        # nano — fastest on CPU
SPECIES_MODEL     = "dennisjooo/Birds-Classifier-EfficientNetB2"

# COCO class id 14 = "bird"
BIRD_CLASS_ID = 14


# ------------------------- Model loading (background) -------------------------

def load_models(status_cb):
    """Load YOLO + HF classifier off the UI thread."""
    global YOLO, hf_pipeline

    status_cb("Loading YOLOv8 detector…")
    from ultralytics import YOLO as _YOLO
    YOLO_ = _YOLO(YOLO_MODEL_NAME)

    status_cb("Loading species classifier (first run downloads ~150 MB)…")
    from transformers import pipeline
    clf = pipeline("image-classification", model=SPECIES_MODEL)

    status_cb("Ready. Point the camera at a bird.")
    return YOLO_, clf


# ------------------------- Wikipedia facts ------------------------------------

def fetch_wiki(species_name):
    """Return (summary, sci_name, thumb_bytes|None). Best-effort, never raises."""
    try:
        # Try to disambiguate toward the bird page
        results = wikipedia.search(species_name + " bird", results=3)
        if not results:
            results = wikipedia.search(species_name, results=3)
        if not results:
            return ("No Wikipedia entry found.", "", None)

        page = wikipedia.page(results[0], auto_suggest=False, redirect=True)
        summary = wikipedia.summary(page.title, sentences=4, auto_suggest=False)

        # Scientific name is usually the italicized bit — grab from infobox via API
        sci_name = ""
        try:
            api = ("https://en.wikipedia.org/w/api.php"
                   "?action=query&format=json&prop=pageimages|pageprops"
                   f"&titles={requests.utils.quote(page.title)}"
                   "&piprop=thumbnail&pithumbsize=400")
            j = requests.get(api, timeout=6).json()
            pages = j["query"]["pages"]
            pg = next(iter(pages.values()))
            thumb_url = pg.get("thumbnail", {}).get("source")
            thumb_bytes = None
            if thumb_url:
                thumb_bytes = requests.get(thumb_url, timeout=6).content
        except Exception:
            thumb_bytes = None

        return (summary, sci_name, thumb_bytes)
    except Exception as e:
        return (f"(Could not fetch info: {e})", "", None)


# ------------------------- Main app -------------------------------------------

class BirdSpotter:
    def __init__(self, root):
        self.root = root
        root.title("BirdSpot Desktop")
        root.configure(bg="#0f1114")
        root.geometry("980x620")

        # State
        self.cap = None
        self.stable_count = 0
        self.last_capture_ts = 0.0
        self.classify_queue = Queue(maxsize=2)
        self.result_queue   = Queue()
        self.running = True
        self.models_ready = False

        self._build_ui()
        self._start_workers()

    # ---------------- UI ----------------
    def _build_ui(self):
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TFrame", background="#0f1114")
        style.configure("TLabel", background="#0f1114", foreground="#f5f5f5",
                        font=("Segoe UI", 10))
        style.configure("Title.TLabel", font=("Segoe UI", 16, "bold"))
        style.configure("Dim.TLabel", foreground="#9aa0a6", font=("Segoe UI", 9))
        style.configure("Sci.TLabel", foreground="#9aa0a6",
                        font=("Segoe UI", 10, "italic"))
        style.configure("Accent.TLabel", foreground="#7cf9c1",
                        font=("Segoe UI", 10, "bold"))

        header = ttk.Frame(self.root, padding=(12, 10))
        header.pack(fill="x")
        ttk.Label(header, text="BirdSpot", style="Title.TLabel").pack(side="left")
        self.status_var = tk.StringVar(value="Starting…")
        ttk.Label(header, textvariable=self.status_var,
                  style="Dim.TLabel").pack(side="right")

        body = ttk.Frame(self.root, padding=(12, 0, 12, 12))
        body.pack(fill="both", expand=True)

        # Left: live camera
        left = ttk.Frame(body)
        left.pack(side="left", fill="both", expand=True)
        self.video_label = tk.Label(left, bg="#000", width=DISPLAY_WIDTH,
                                    height=int(DISPLAY_WIDTH * 0.75))
        self.video_label.pack(fill="both", expand=True)
        ttk.Label(left, text="Live camera",
                  style="Dim.TLabel").pack(anchor="w", pady=(4, 0))

        # Right: last capture + facts
        right = ttk.Frame(body, padding=(12, 0, 0, 0))
        right.pack(side="right", fill="both", expand=True)

        self.capture_label = tk.Label(right, bg="#111",
                                      width=CAPTURE_WIDTH,
                                      height=int(CAPTURE_WIDTH * 0.75))
        self.capture_label.pack(anchor="n")

        self.name_var = tk.StringVar(value="Waiting for a bird…")
        self.sci_var  = tk.StringVar(value="")
        self.conf_var = tk.StringVar(value="")
        ttk.Label(right, textvariable=self.name_var,
                  style="Title.TLabel").pack(anchor="w", pady=(10, 0))
        ttk.Label(right, textvariable=self.sci_var,
                  style="Sci.TLabel").pack(anchor="w")
        ttk.Label(right, textvariable=self.conf_var,
                  style="Accent.TLabel").pack(anchor="w", pady=(2, 6))

        self.facts_text = tk.Text(right, bg="#0f1114", fg="#e6e6e6",
                                  wrap="word", relief="flat",
                                  font=("Segoe UI", 10), height=12)
        self.facts_text.pack(fill="both", expand=True)
        self.facts_text.insert("1.0",
            "Ecological facts will appear here after the first detection.")
        self.facts_text.config(state="disabled")

        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

    def set_status(self, msg):
        self.status_var.set(msg)

    # ---------------- Workers ----------------
    def _start_workers(self):
        # Model loader
        threading.Thread(target=self._load_models_thread, daemon=True).start()
        # Camera loop starts once models are ready — schedule check
        self.root.after(100, self._await_models)
        # Result poller
        self.root.after(100, self._poll_results)
        # Classification worker
        threading.Thread(target=self._classify_worker, daemon=True).start()

    def _load_models_thread(self):
        global YOLO, hf_pipeline
        try:
            YOLO, hf_pipeline = load_models(self.set_status)
            self.models_ready = True
        except Exception as e:
            self.set_status(f"Model load failed: {e}")

    def _await_models(self):
        if self.models_ready:
            self._open_camera()
            self._camera_loop()
        else:
            self.root.after(200, self._await_models)

    def _open_camera(self):
        self.cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  FRAME_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
        if not self.cap.isOpened():
            self.set_status("Could not open webcam.")
        else:
            self.set_status("Watching for birds…")

    # ---------------- Main frame loop ----------------
    def _camera_loop(self):
        if not self.running:
            return
        ok, frame = (False, None)
        if self.cap is not None:
            ok, frame = self.cap.read()

        if ok:
            display_frame = frame.copy()
            bird_box = None

            # Run YOLO detection
            try:
                results = YOLO(frame, verbose=False, conf=DETECT_CONF,
                               classes=[BIRD_CLASS_ID], imgsz=480)
                boxes = results[0].boxes
                if boxes is not None and len(boxes) > 0:
                    # take highest-confidence bird
                    confs = boxes.conf.cpu().numpy()
                    idx = int(np.argmax(confs))
                    x1, y1, x2, y2 = boxes.xyxy[idx].cpu().numpy().astype(int)
                    conf = float(confs[idx])
                    bird_box = (x1, y1, x2, y2, conf)
                    cv2.rectangle(display_frame, (x1, y1), (x2, y2),
                                  (124, 249, 193), 2)
                    cv2.putText(display_frame, f"bird {conf:.2f}",
                                (x1, max(0, y1 - 6)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                                (124, 249, 193), 2)
            except Exception as e:
                self.set_status(f"Detector error: {e}")

            # Debounce / trigger capture
            now = time.time()
            if bird_box is not None:
                self.stable_count += 1
                if (self.stable_count >= STABLE_FRAMES
                        and now - self.last_capture_ts > COOLDOWN_SEC):
                    x1, y1, x2, y2, conf = bird_box
                    pad = 10
                    h, w = frame.shape[:2]
                    xa, ya = max(0, x1 - pad), max(0, y1 - pad)
                    xb, yb = min(w, x2 + pad), min(h, y2 + pad)
                    crop = frame[ya:yb, xa:xb].copy()
                    self.last_capture_ts = now
                    self.stable_count = 0
                    self._trigger_capture(crop, conf)
            else:
                self.stable_count = max(0, self.stable_count - 1)

            # Push frame to Tk
            self._show_frame_on_label(display_frame, self.video_label,
                                      DISPLAY_WIDTH)

        # ~25 FPS
        self.root.after(40, self._camera_loop)

    def _trigger_capture(self, crop_bgr, det_conf):
        self.set_status(f"Bird detected ({det_conf:.2f}) — identifying…")
        # Show the crop immediately as "last capture"
        self._show_frame_on_label(crop_bgr, self.capture_label, CAPTURE_WIDTH)
        # Queue classification
        try:
            self.classify_queue.put_nowait(crop_bgr)
        except Exception:
            pass

    # ---------------- Classification worker ----------------
    def _classify_worker(self):
        while self.running:
            try:
                crop_bgr = self.classify_queue.get(timeout=0.3)
            except Empty:
                continue
            if hf_pipeline is None:
                continue
            try:
                rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
                pil = Image.fromarray(rgb)
                preds = hf_pipeline(pil, top_k=1)
                top = preds[0]
                species = top["label"]
                score   = float(top["score"])
                # Wikipedia lookup
                summary, sci_name, thumb = fetch_wiki(species)
                self.result_queue.put({
                    "species": species,
                    "score":   score,
                    "summary": summary,
                    "sci":     sci_name,
                    "thumb":   thumb,
                })
            except Exception as e:
                self.result_queue.put({"error": str(e)})

    def _poll_results(self):
        try:
            while True:
                res = self.result_queue.get_nowait()
                self._apply_result(res)
        except Empty:
            pass
        self.root.after(150, self._poll_results)

    def _apply_result(self, res):
        if "error" in res:
            self.set_status(f"Classifier error: {res['error']}")
            return
        self.name_var.set(res["species"])
        self.sci_var.set(res["sci"] or "")
        self.conf_var.set(f"confidence {res['score']*100:.1f}%")
        self.facts_text.config(state="normal")
        self.facts_text.delete("1.0", "end")
        self.facts_text.insert("1.0", res["summary"])
        self.facts_text.config(state="disabled")
        if res.get("thumb"):
            try:
                img = Image.open(io.BytesIO(res["thumb"])).convert("RGB")
                self._show_pil_on_label(img, self.capture_label, CAPTURE_WIDTH)
            except Exception:
                pass
        self.set_status(f"Identified: {res['species']}. Watching…")

    # ---------------- Image helpers ----------------
    def _show_frame_on_label(self, frame_bgr, label, target_w):
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        self._show_pil_on_label(pil, label, target_w)

    def _show_pil_on_label(self, pil_img, label, target_w):
        w, h = pil_img.size
        scale = target_w / w
        new_size = (target_w, int(h * scale))
        pil_img = pil_img.resize(new_size, Image.LANCZOS)
        tkimg = ImageTk.PhotoImage(pil_img)
        label.configure(image=tkimg, width=new_size[0], height=new_size[1])
        label.image = tkimg  # prevent GC

    # ---------------- Shutdown ----------------
    def on_close(self):
        self.running = False
        try:
            if self.cap is not None:
                self.cap.release()
        except Exception:
            pass
        self.root.destroy()


def main():
    root = tk.Tk()
    BirdSpotter(root)
    root.mainloop()


if __name__ == "__main__":
    main()
