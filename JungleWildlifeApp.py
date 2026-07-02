"""
Jungle Wildlife — Custom YOLOv11 (+ optional COCO SSD models)
"""

import os, sys, csv, time, threading
from datetime import datetime
from collections import deque

from tkinter import *
from tkinter import filedialog, messagebox

import numpy as np
import cv2
from PIL import Image, ImageTk, ImageDraw, ImageFont
import winsound  # Windows-only

# ===================== Resource path =====================
def resource_path(rel_path: str) -> str:
    # When frozen by PyInstaller, use the folder of the executable
    if getattr(sys, "frozen", False):
        base = os.path.dirname(sys.executable)
    else:
        base = os.path.abspath(".")
    return os.path.join(base, rel_path)

# ===================== YOLO =====================
try:
    from ultralytics import YOLO
except ImportError:
    raise SystemExit("Install YOLO first:\n  pip install ultralytics")

# ===================== CONFIG =====================
DEFAULT_CUSTOM_WEIGHTS = resource_path("best.pt")
LOG_FILE     = "wildlife_detections.csv"
WEBCAM_INDEX = 0

CANVAS_W, CANVAS_H = 680, 420
DEFAULT_WIN = "1400x820"

CAPTURE_FPS          = 20
CAPTURE_W, CAPTURE_H = 1280, 720
TARGET_LOOP_HZ       = 10
TARGET_DT            = 1.0 / TARGET_LOOP_HZ

INFER_IMG_SIZE       = 640

SOUNDS_DIR     = resource_path("sounds")
GENERIC_SOUND  = os.path.join(SOUNDS_DIR, "jungle.wav")
SOUND_COOLDOWN = 3.0

CONF_CUSTOM = 0.55
CONF_COCO   = 0.55

LABEL_FONT_SCALE   = 0.05   # was 0.11
LABEL_PAD_SCALE    = 0.008  # was 0.018
BADGE_RADIUS_SCALE = 0.015  # was 0.028
BOX_THICK_SCALE    = 0.006  # was 0.010

EMOJI = {
    "lion":"🦁","tiger":"🐅","leopard":"🐆","cheetah":"🐆","jaguar":"🐆","panther":"🐆",
    "dog":"🐶","wolf":"🐺","fox":"🦊","dingo":"🐕","coyote":"🐺",
    "monkey":"🐒","chimpanzee":"🦍","gorilla":"🦍","baboon":"🐒","orangutan":"🦧",
    "deer":"🦌","antelope":"🦌","gazelle":"🦌","goat":"🐐","sheep":"🐑","cow":"🐄","bison":"🦬",
    "buffalo":"🦬","yak":"🐂","camel":"🐫","llama":"🦙","alpaca":"🦙","zebra":"🦓","giraffe":"🦒",
    "horse":"🐎","donkey":"🐴","pig":"🐖","rhino":"🦏","elephant":"🐘",
    "cat":"🐱","rabbit":"🐰","hare":"🐰","mouse":"🐭","rat":"🐭","squirrel":"🐿️","otter":"🦦",
    "raccoon":"🦝","panda":"🐼","koala":"🐨","kangaroo":"🦘","badger":"🦡","skunk":"🦨","hedgehog":"🦔",
    "bird":"🐦","eagle":"🦅","owl":"🦉","parrot":"🦜","penguin":"🐧","swan":"🦢","peacock":"🦚",
    "flamingo":"🦩","duck":"🦆","turkey":"🦃",
    "snake":"🐍","lizard":"🦎","crocodile":"🐊","turtle":"🐢","frog":"🐸",
    "shark":"🦈","dolphin":"🐬","whale":"🐋","seal":"🦭",
    "butterfly":"🦋","bee":"🐝","beetle":"🪲",
    "unknown":"❓"
}
DEFAULT_EMOJI = "•"

# map these to Unknown (avoid humans shown as apes)
HUMAN_LIKE = {"chimpanzee", "monkey", "gorilla", "baboon", "orangutan","hippopotamus"}

def ensure_dirs():
    os.makedirs(SOUNDS_DIR, exist_ok=True)

def label_with_emoji(name: str, conf: float) -> str:
    e = EMOJI.get(name.lower(), DEFAULT_EMOJI)
    return f"{name} {e} {conf:.2f}"

# ===================== Logging =====================
class DetectionLogger:
    def __init__(self, path):
        self.path = path
        if not os.path.exists(path):
            with open(path, "w", newline="") as f:
                csv.writer(f).writerow(
                    ["timestamp","date","time","day","species","confidence","model","inference_ms"]
                )
    def log(self, species, conf, model_name, inf_ms):
        now = datetime.now()
        with open(self.path, "a", newline="") as f:
            csv.writer(f).writerow([
                now.isoformat(), str(now.date()), now.strftime("%H:%M:%S"), now.strftime("%A"),
                species, f"{conf:.3f}", model_name, f"{inf_ms:.1f}"
            ])

# ===================== Sound =====================
class Sounder:
    def __init__(self):
        self.last = 0.0
    def play(self, path):
        now = time.time()
        if now - self.last < SOUND_COOLDOWN:
            return
        self.last = now
        if os.path.exists(path):
            threading.Thread(
                target=winsound.PlaySound,
                args=(path, winsound.SND_FILENAME | winsound.SND_ASYNC),
                daemon=True
            ).start()

# ===================== Capture Thread =====================
class CaptureThread:
    def __init__(self, index=0):
        self.index = index
        self.cap = None
        self.q = deque(maxlen=1)
        self.alive = False
        self.thread = None
    def start(self):
        self.cap = cv2.VideoCapture(self.index, cv2.CAP_DSHOW)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  CAPTURE_W)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAPTURE_H)
        self.cap.set(cv2.CAP_PROP_FPS, CAPTURE_FPS)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        try:
            fourcc = cv2.VideoWriter_fourcc(*'MJPG')
            self.cap.set(cv2.CAP_PROP_FOURCC, fourcc)
        except Exception:
            pass
        if not self.cap.isOpened():
            raise RuntimeError("Cannot access webcam")
        self.alive = True
        self.thread = threading.Thread(target=self._reader, daemon=True)
        self.thread.start()
    def _reader(self):
        while self.alive:
            ok, frame = self.cap.read()
            if ok:
                self.q.append(frame)
    def read_latest(self):
        return self.q[-1].copy() if self.q else None
    def stop(self):
        self.alive = False
        try:
            if self.thread:
                self.thread.join(timeout=0.2)
        except Exception:
            pass
        if self.cap:
            self.cap.release()
            self.cap = None

# ===================== Detector =====================
class HybridDetector:
    def __init__(self, ui_status):
        self.ui_status = ui_status
        self.custom = None
        self.custom_names = {}
        self.coco = None
        self.coco_names = {}
        self.coco_enabled = False
        self._load_custom(DEFAULT_CUSTOM_WEIGHTS)
    def enable_coco(self, enable: bool):
        if enable and self.coco is None:
            self.ui_status("Loading COCO SSD (yolov8n.pt) ...")
            self.coco = YOLO("yolov8n.pt")
            self.coco_names = self._names(self.coco)
            self.ui_status("✅ COCO SSD loaded")
        self.coco_enabled = enable
        self.ui_status(f"COCO SSD: {'ON' if enable else 'OFF'}")
    @staticmethod
    def _names(model):
        return model.names if hasattr(model, "names") else getattr(model.model, "names", {})
    def _load_custom(self, path):
        if not os.path.exists(path):
            self.ui_status("best.pt not found — select your YOLOv11 weights.")
            picked = filedialog.askopenfilename(
                title="Select YOLOv11 best.pt",
                filetypes=[("PyTorch Weights","*.pt")]
            )
            if not picked:
                raise FileNotFoundError("No weights selected.")
            path = picked
        self.custom = YOLO(path)
        self.custom_names = self._names(self.custom)
        cls_str = ", ".join([str(v) for _, v in sorted(self.custom_names.items())])
        self.ui_status(f"✅ Loaded custom YOLOv11: {os.path.basename(path)}")
        self.ui_status(f"Classes: {cls_str}")
    @staticmethod
    def _norm(result, names, model_tag, h, w):
        out = []
        for b in result.boxes:
            cls = int(b.cls[0])
            x1, y1, x2, y2 = b.xyxy[0].cpu().numpy().tolist()
            ymin, xmin, ymax, xmax = y1 / h, x1 / w, y2 / h, x2 / w
            out.append({
                "box": [ymin, xmin, ymax, xmax],
                "score": float(b.conf[0]),
                "label": names.get(cls, f"class_{cls}"),
                "model": model_tag
            })
        return out
    def detect(self, rgb, conf_custom=CONF_CUSTOM, conf_coco=CONF_COCO):
        h, w = rgb.shape[:2]
        res_c = self.custom.predict(
            source=rgb, conf=conf_custom, verbose=False, imgsz=INFER_IMG_SIZE
        )[0]
        res_c.boxes = res_c.boxes[res_c.boxes.conf > conf_custom]
        dets = self._norm(res_c, self.custom_names, "YOLOv11", h, w)
        if self.coco_enabled and self.coco is not None:
            res_s = self.coco.predict(
                source=rgb, conf=conf_coco, verbose=False, imgsz=INFER_IMG_SIZE
            )[0]
            res_s.boxes = res_s.boxes[res_s.boxes.conf > conf_coco]
            dets += self._norm(res_s, self.coco_names, "COCO", h, w)
        return dets

# ===================== App =====================
class App:
    def __init__(self, root):
        self.root = root
        self.root.title("Jungle Wildlife — Custom YOLOv11 (+ COCO SSD Models)")
        self.root.geometry(DEFAULT_WIN)
        try:
            self.root.state('zoomed')
        except Exception:
            self.root.attributes('-zoomed', True)
        self.root.resizable(True, True)
        try:
            self.root.tk.call('tk', 'scaling', 1.0)
        except Exception:
            pass
        self.colors = {
            'bg'     : '#0e1b14',
            'panel'  : '#152920',
            'sidebar': '#0f2419',
            'header' : '#0b2e1f',
            'accent' : '#2ecc71',
            'success': '#27ae60',
            'danger' : '#e74c3c',
            'warning': '#f39c12',
            'text'   : '#eaf7ef',
            'muted'  : '#a2d2b4'
        }
        self.root.configure(bg=self.colors['bg'])
        ensure_dirs()
        self.logger = DetectionLogger(LOG_FILE)
        self.sounder = Sounder()
        self.sound_enabled = True
        self.is_maximized = True
        self.cap_thread = None
        self.is_detecting = False
        self.total = 0
        self.species = {}
        self.fps = 0.0
        self.inf_ms = 0.0
        self._build_ui()
        self.detector = HybridDetector(self._status)
        self.detector.enable_coco(False)
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        self.root.bind("<F11>", lambda e: self.toggle_maximize())
        self._status("Custom YOLOv11 ready. COCO SSD OFF by default.")
        self.emoji_font = None
        self._emoji_font_path = None
        for font_name in ["seguiemj.ttf", "Segoe UI Emoji.ttf", "SegoeUIEmoji.ttf"]:
            candidate = os.path.join(
                os.environ.get("WINDIR", "C:\\Windows"), "Fonts", font_name
            )
            if os.path.exists(candidate):
                try:
                    self.emoji_font = ImageFont.truetype(candidate, 22)
                    self._emoji_font_path = candidate
                    break
                except Exception:
                    pass
        if self.emoji_font is None:
            self.emoji_font = ImageFont.load_default()
            self._status("⚠️ Emoji font not found; using plain text fallback.")
    def _style_button(self, btn, base, hover):
        btn.configure(bg=base, activebackground=hover, bd=0, relief=FLAT,
                      fg='white', cursor="hand2")
        def on_enter(e): btn.configure(bg=hover)
        def on_leave(e): btn.configure(bg=base)
        btn.bind("<Enter>", on_enter)
        btn.bind("<Leave>", on_leave)
    def _get_font(self, px):
        size = max(20, int(px * 1.3))
        if self._emoji_font_path:
            try:
                return ImageFont.truetype(self._emoji_font_path, size)
            except Exception:
                return self.emoji_font
        return self.emoji_font

    def _build_ui(self):
        header = Frame(self.root, bg=self.colors['header'], height=70)
        header.pack(fill=X); header.pack_propagate(False)
        Label(
            header,
            text="🦁 Jungle Wildlife Animal Object Detection",
            font=("Segoe UI", 19, "bold"),
            bg=self.colors['header'],
            fg=self.colors['text']
        ).pack(side=LEFT, padx=22, pady=10)
        stats = Frame(header, bg=self.colors['header']); stats.pack(side=RIGHT, padx=22)
        self.lbls = []
        for t in ("Detections: 0", "Species: 0", "FPS: 0.0", "Infer: 0.0 ms"):
            l = Label(
                stats,
                text=t,
                font=("Segoe UI", 11, "bold"),
                bg=self.colors['header'],
                fg=self.colors['text']
            )
            l.pack(side=LEFT, padx=8)
            self.lbls.append(l)

        container = Frame(self.root, bg=self.colors['bg'])
        container.pack(fill=BOTH, expand=True, padx=10, pady=10)

        # fixed sidebar, tall enough so status is visible
        side = Frame(container, bg=self.colors['sidebar'], width=360, height=700)
        side.pack(side=LEFT, fill=Y)
        side.pack_propagate(False)

        about_text = (
            "🌿 Jungle Wildlife Detection App\n\n"
            "This system uses a custom-trained YOLOv11 model to identify wild animals "
            "in real time from webcam or uploaded images.\n\n"
            "⚙️ Key Features:\n"
            "• Deep learning–based animal recognition\n"
            "• Smooth, low-latency webcam detection\n"
            "• Emoji-enhanced labels for clarity\n"
            "• Automatic logging of detections (CSV)\n"
            "• Optional jungle sound alerts\n\n"
            "Designed as a compact wildlife monitoring tool that blends AI accuracy "
            "with an immersive user experience."
        )

        Label(
            side,
            text="📚 About",
            font=("Segoe UI", 14, "bold"),
            bg=self.colors['sidebar'],
            fg=self.colors['text']
        ).pack(pady=(18, 6), anchor=W, padx=18)

        Label(
            side,
            text=about_text,
            bg=self.colors['sidebar'],
            fg=self.colors['muted'],
            font=("Segoe UI", 10),
            justify=LEFT,
            wraplength=330
        ).pack(padx=18, pady=(0, 10))

        Label(
            side,
            text="🎮 Controls",
            font=("Segoe UI", 14, "bold"),
            bg=self.colors['sidebar'],
            fg=self.colors['text']
        ).pack(pady=(4, 6), anchor=W, padx=18)

        self.start_btn = Button(
            side,
            text="▶️  START WEBCAM",
            font=("Segoe UI", 13, "bold"),
            command=self.start
        )
        self._style_button(self.start_btn, self.colors['success'], "#2bc46e")
        self.start_btn.pack(fill=X, padx=18, pady=4)

        self.stop_btn = Button(
            side,
            text="⏹️  STOP",
            font=("Segoe UI", 13, "bold"),
            state=DISABLED,
            command=self.stop
        )
        self._style_button(self.stop_btn, self.colors['danger'], "#ff6a58")
        self.stop_btn.pack(fill=X, padx=18, pady=4)

        btn_up = Button(
            side,
            text="📸  Upload Image",
            font=("Segoe UI", 13, "bold"),
            command=self.upload
        )
        self._style_button(btn_up, self.colors['accent'], "#3ee283")
        btn_up.pack(fill=X, padx=18, pady=4)

        btn_exp = Button(
            side,
            text="💾  Export Log",
            font=("Segoe UI", 13, "bold"),
            command=self.export_log
        )
        self._style_button(btn_exp, self.colors['warning'], "#ffb237")
        btn_exp.pack(fill=X, padx=18, pady=4)

        self._sound_var = BooleanVar(value=True)
        Checkbutton(
            side,
            text="🔊 Enable sound",
            variable=self._sound_var,
            onvalue=True,
            offvalue=False,
            command=self._toggle_sound,
            bg=self.colors['sidebar'],
            fg=self.colors['text'],
            selectcolor=self.colors['panel'],
            font=("Segoe UI", 12, "bold")
        ).pack(fill=X, padx=18, pady=(4, 2))

        self._coco_var = BooleanVar(value=False)
        Checkbutton(
            side,
            text="🧩 Enable COCO SSD Models",
            variable=self._coco_var,
            onvalue=True,
            offvalue=False,
            command=self._toggle_coco,
            bg=self.colors['sidebar'],
            fg=self.colors['text'],
            selectcolor=self.colors['panel'],
            font=("Segoe UI", 12, "bold")
        ).pack(fill=X, padx=18, pady=(0, 8))

        Label(
            side,
            text="📋 Status",
            font=("Segoe UI", 14, "bold"),
            bg=self.colors['sidebar'],
            fg=self.colors['text']
        ).pack(pady=(6, 4), anchor=W, padx=18)

        self.status = Text(
            side,
            font=("Consolas", 10),
            bg=self.colors['panel'],
            fg='#9CFF9C',
            height=6,
            relief=FLAT,
            wrap=WORD
        )
        self.status.pack(fill=X, padx=18, pady=(0, 10))

        main = Frame(container, bg=self.colors['bg'])
        main.pack(side=RIGHT, fill=BOTH, expand=True, padx=(14, 0))

        Label(
            main,
            text="🎥 Live Feed",
            font=("Segoe UI", 16, "bold"),
            bg=self.colors['bg'],
            fg=self.colors['text']
        ).pack(pady=(0, 8), anchor=W)

        frame = Frame(main, bg='#000', bd=2, relief=SOLID)
        frame.pack(padx=6, pady=(0, 10))

        self.canvas = Canvas(
            frame,
            width=CANVAS_W,
            height=CANVAS_H,
            bg='#000',
            highlightthickness=0
        )
        self.canvas.pack()
        self.canvas.create_text(
            CANVAS_W//2,
            CANVAS_H//2,
            text="Ready.\nClick START WEBCAM.",
            font=("Segoe UI", 16),
            fill='#8dbf9b',
            justify=CENTER,
            tags="ph"
        )

        Label(
            main,
            text="📝 Detection Log (latest on top)",
            font=("Segoe UI", 15, "bold"),
            bg=self.colors['bg'],
            fg=self.colors['text']
        ).pack(pady=(10, 0), anchor=W)

        logwrap = Frame(main, bg=self.colors['bg'])
        logwrap.pack(fill=BOTH, expand=True)

        self.det_log = Text(
            logwrap,
            font=("Consolas", 10),
            bg=self.colors['panel'],
            fg=self.colors['muted'],
            height=7,
            relief=FLAT
        )
        self.det_log.pack(side=LEFT, fill=BOTH, expand=True)

        sb = Scrollbar(logwrap, orient=VERTICAL, command=self.det_log.yview)
        sb.pack(side=RIGHT, fill=Y)
        self.det_log.config(yscrollcommand=sb.set)

    # ---------- window + status ----------
    def toggle_maximize(self):
        self.is_maximized = not getattr(self, "is_maximized", False)
        if self.is_maximized:
            try:
                self.root.state('zoomed')
            except Exception:
                self.root.attributes('-zoomed', True)
        else:
            self.root.state('normal')
            self.root.geometry(DEFAULT_WIN)
    def _toggle_sound(self):
        self.sound_enabled = bool(self._sound_var.get())
        self._status("🔊 Sound: ON" if self.sound_enabled else "🔇 Sound: OFF")
    def _toggle_coco(self):
        self.detector.enable_coco(bool(self._coco_var.get()))
    def _status(self, msg):
        ts = datetime.now().strftime("%H:%M:%S")
        self.status.insert("end", f"[{ts}] {msg}\n")
        self.status.see("end")
    def _log_line(self, species, conf, model, ms):
        ts = datetime.now().strftime("%H:%M:%S")
        self.det_log.insert(
            "1.0",
            f"{ts}  |  {species}  |  {model}  |  {conf:.2f}  |  {ms:.1f} ms\n"
        )

    # ---------- drawing ----------
    def _draw_detections(self, rgb, detections):
    h, w = rgb.shape[:2]
    pil = Image.fromarray(rgb)
    draw = ImageDraw.Draw(pil)

    # thickness and sizes based on image size (NOT canvas size)
    thickness = max(1, int(min(w, h) * BOX_THICK_SCALE))

    # try very conservative scales for small box
    font_px   = int(h * 0.012)   # ~3.5% of image height
    pad       = int(h * 0.0005)   # small padding
    radius    = int(h * 0.008)   # small rounded corners
    font      = self._get_font(font_px)

    for det in detections:
        ymin, xmin, ymax, xmax = det["box"]
        x1, y1 = int(xmin * w), int(ymin * h)
        x2, y2 = int(xmax * w), int(ymax * h)

        name  = det["label"]
        score = det["score"]

        if name.lower() in HUMAN_LIKE:
            name = "Unknown"
            score = 0.0

        label = label_with_emoji(name, score)

        # green detection box
        draw.rectangle([x1, y1, x2, y2],
                       outline=(0, 255, 0),
                       width=thickness)

        # measure text
        bbox = draw.textbbox((0, 0), label, font=font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]

        # compact badge just above box
        bx1 = x1
        by1 = max(0, y1 - th - 2 * pad)
        bx2 = x1 + tw + 2 * pad
        by2 = by1 + th + 2 * pad

        draw.rounded_rectangle(
            [bx1, by1, bx2, by2],
            radius=radius,
            fill=(0, 200, 0)
        )
        draw.text(
            (bx1 + pad, by1 + pad),
            label,
            font=font,
            fill=(0, 0, 0)
        )

    pil = pil.resize((CANVAS_W, CANVAS_H), Image.LANCZOS)
    return pil
 # ---------- camera loop ----------
    def start(self):
        if self.is_detecting:
            return
        try:
            self.cap_thread = CaptureThread(WEBCAM_INDEX)
            self.cap_thread.start()
        except Exception as e:
            messagebox.showerror("Camera Error", str(e))
            return
        self.is_detecting = True
        self.start_btn.config(state=DISABLED)
        self.stop_btn.config(state=NORMAL)
        self.canvas.delete("ph")
        self._status("🟢 Webcam detection started")
        threading.Thread(target=self._loop, daemon=True).start()
    def stop(self):
        self.is_detecting = False
        if self.cap_thread:
            self.cap_thread.stop()
            self.cap_thread = None
        self.start_btn.config(state=NORMAL)
        self.stop_btn.config(state=DISABLED)
        self._status("🔴 Detection stopped")
        self.canvas.delete("all")
        self.canvas.create_text(
            CANVAS_W//2, CANVAS_H//2,
            text="Detection Stopped\n\nClick START to resume",
            font=("Segoe UI", 16),
            fill="#8dbf9b", justify=CENTER, tags="ph"
        )
    def _loop(self):
        frame_count = 0
        t_start = time.time()
        while self.is_detecting:
            t0 = time.time()
            if not self.cap_thread:
                break
            frame_bgr = self.cap_thread.read_latest()
            if frame_bgr is None:
                time.sleep(0.02)
                continue
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            ti0 = time.perf_counter()
            detections = self.detector.detect(rgb)
            ti1 = time.perf_counter()
            self.inf_ms = (ti1 - ti0) * 1000.0
            pil = self._draw_detections(rgb, detections)
            self._update_canvas(pil)
              for d in detections:
                 name = d["label"]
                 if name.lower() in HUMAN_LIKE:
                 name = "Unknown"
                 self.total += 1
                 self.species[name] = self.species.get(name, 0) + 1
                 self.logger.log(name, d["score"], d["model"], self.inf_ms)
                 self._log_line(name, d["score"], d["model"], self.inf_ms)

              # play sound if enabled
               if self.sound_enabled:
              self.sounder.play(GENERIC_SOUND)

                        frame_count += 1
            elapsed = time.time() - t_start
            if elapsed > 0:
                self.fps = frame_count / elapsed
            self._update_stats()
            loop_time = time.time() - t0
            sleep_for = max(0.0, TARGET_DT - loop_time)
            time.sleep(sleep_for)
    def _update_canvas(self, pil_img):
        imgtk = ImageTk.PhotoImage(image=pil_img)
        self.canvas.create_image(0, 0, anchor=NW, image=imgtk)
        self.canvas.imgtk = imgtk
    def _update_stats(self):
        self.lbls[0].config(text=f"Detections: {self.total}")
        self.lbls[1].config(text=f"Species: {len(self.species)}")
        self.lbls[2].config(text=f"FPS: {self.fps:.1f}")
        self.lbls[3].config(text=f"Infer: {self.inf_ms:.1f} ms")

    # ---------- upload / export / close ----------
    def upload(self):
        path = filedialog.askopenfilename(
            title="Select Image",
            filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp")]
        )
        if not path:
            return
        img = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
        ti0 = time.perf_counter()
        detections = self.detector.detect(img)
        ti1 = time.perf_counter()
        self.inf_ms = (ti1 - ti0) * 1000.0
        pil = self._draw_detections(img, detections)
        self._update_canvas(pil)
        for d in detections:
            name = d["label"]
            if name.lower() in HUMAN_LIKE:
                name = "Unknown"
            self.logger.log(name, d["score"], d["model"], self.inf_ms)
            self._log_line(name, d["score"], d["model"], self.inf_ms)
            self.species[name] = self.species.get(name, 0) + 1
            self.total += 1
        self._update_stats()
        self._status(f"✅ Processed image: {os.path.basename(path)}")
    def export_log(self):
        if not os.path.exists(LOG_FILE):
            messagebox.showinfo("No Log", "Nothing to export yet.")
            return
        dest = filedialog.asksaveasfilename(
            defaultextension=".csv",
            filetypes=[("CSV","*.csv")],
            initialfile=f"wildlife_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        )
        if dest:
            import shutil
            shutil.copy(LOG_FILE, dest)
            messagebox.showinfo("Exported", dest)
    def on_close(self):
        self.stop()
        self.root.destroy()

def main():
    root = Tk()
    app = App(root)
    root.mainloop()

if __name__ == "__main__":
    main()
