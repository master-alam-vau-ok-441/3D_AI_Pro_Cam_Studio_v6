import os
import sys
import json
import time
import logging
import traceback
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSlider,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from modules.ai_engine import AI_MODELS, AIStudioEngine
from modules.effects import (
    MANYCAMEFFECTS,
    OBS_EFFECTS,
    EFFECT_LIST,
    animate_image_to_frame,
    apply_background,
    apply_effect,
    draw_identity_badge,
    draw_text_overlay,
)
from modules.liveness import LivenessVerifier
from modules.style import STUDIO_V6_QSS
from modules.vcam import SafeVirtualCamera

APP_NAME = "3D_AI_Pro_Cam"
OUT_W, OUT_H, FPS = 640, 480, 24

DATA_DIR = Path(os.environ.get("LOCALAPPDATA", Path.home())) / APP_NAME
CAPTURES_DIR = DATA_DIR / "captures"
PROFILES_DIR = DATA_DIR / "profiles"
LOG_FILE = DATA_DIR / "crash.log"

for _d in (DATA_DIR, CAPTURES_DIR, PROFILES_DIR):
    try:
        _d.mkdir(parents=True, exist_ok=True)
    except Exception:
        pass

logging.basicConfig(
    filename=str(LOG_FILE),
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)


def install_exception_hook():
    def _hook(exc_type, exc_value, exc_tb):
        err = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
        logging.error("Unhandled exception:\n%s", err)
    sys.excepthook = _hook


def bgr_to_pixmap(frame: np.ndarray, w: int, h: int) -> QPixmap:
    if frame is None or frame.size == 0:
        return QPixmap()
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    fh, fw, ch = rgb.shape
    qimg = QImage(rgb.data, fw, fh, ch * fw, QImage.Format_RGB888)
    return QPixmap.fromImage(qimg).scaled(w, h, Qt.KeepAspectRatio, Qt.FastTransformation)


def make_standby(title: str = "3D AI PRO CAM", sub: str = "Load Photo or Load Video") -> np.ndarray:
    c = np.full((OUT_H, OUT_W, 3), (38, 44, 54), dtype=np.uint8)
    cv2.rectangle(c, (16, 16), (OUT_W - 16, OUT_H - 16), (110, 125, 145), 2)
    cv2.putText(c, title, (160, OUT_H // 2 - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (241, 245, 249), 2, cv2.LINE_AA)
    cv2.putText(c, sub, (170, OUT_H // 2 + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (148, 163, 184), 1, cv2.LINE_AA)
    return c


class SlotCard(QFrame):
    def __init__(self, index: int, on_select, on_add):
        super().__init__()
        self.index = index
        self.on_select = on_select
        self.on_add = on_add
        self.img = None
        self.media_type = "image"
        self.label_text = f"Slot {index + 1}"
        self.setObjectName("Panel")

        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.setSpacing(3)

        self.thumb = QLabel("+")
        self.thumb.setAlignment(Qt.AlignCenter)
        self.thumb.setMinimumHeight(112)
        self.thumb.setStyleSheet("background:#cbd5e1;color:#334155;font-size:26px;font-weight:700;border-radius:4px;")
        lay.addWidget(self.thumb)

        row = QHBoxLayout()
        self.badge = QLabel("SLOT")
        self.badge.setStyleSheet("font-size:10px;font-weight:700;padding:2px 6px;border-radius:3px;background:#e2e8f0;color:#334155;")
        btn_load = QPushButton("Load")
        btn_load.setFixedHeight(22)
        btn_load.clicked.connect(lambda: self.on_add(self.index))
        row.addWidget(self.badge)
        row.addStretch()
        row.addWidget(btn_load)
        lay.addLayout(row)

    def set_image(self, img, name: str = "", media_type: str = "image"):
        self.img = img
        self.media_type = media_type
        if name:
            self.label_text = name
        if img is not None:
            self.thumb.setPixmap(bgr_to_pixmap(img, 205, 112))
        else:
            self.thumb.setPixmap(QPixmap())
            self.thumb.setText("+")

    def set_live(self, live: bool):
        if live:
            self.badge.setText("VID LIVE" if self.media_type == "video" else "LIVE")
            self.badge.setStyleSheet("font-size:10px;font-weight:700;padding:2px 6px;border-radius:3px;background:#16a34a;color:#ffffff;")
            self.setStyleSheet("QFrame#Panel { border: 2px solid #16a34a; }")
        else:
            prefix = "[V] " if self.media_type == "video" else ""
            self.badge.setText((prefix + self.label_text)[:12])
            self.badge.setStyleSheet("font-size:10px;font-weight:700;padding:2px 6px;border-radius:3px;background:#e2e8f0;color:#334155;")
            self.setStyleSheet("")

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.on_select(self.index)
        super().mousePressEvent(event)


class ProCamStudioV6(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("3D AI Pro Cam Studio v6 (Photo + Video Upload + OBS Safe)")
        self.resize(1360, 830)
        self.setAcceptDrops(True)

        try:
            cv2.setNumThreads(2)
        except Exception:
            pass

        self.ai_engine = AIStudioEngine()
        self.liveness = LivenessVerifier()
        self.vcam = SafeVirtualCamera(OUT_W, OUT_H, FPS)

        self.cap = None
        self.use_webcam = False
        self.cam_fail_count = 0
        self.video_cap = None
        self.video_path = None
        self.video_total_frames = 0
        self.video_fps = float(FPS)
        self.video_frame_idx = 0
        self.last_video_frame = None

        self.bg_img = None
        self.current_frame = make_standby()
        self.phase = 0.0
        self.playing = True
        self.loop_playlist = True
        self.recording = False
        self.writer = None
        self._in_tick = False

        self.active_slot = 0
        self.slots = [{"type": "empty", "img": None, "path": None, "name": f"Slot {i+1}"} for i in range(6)]
        self.slot_cards = []

        self.current_effect = "Normal"
        self.current_ai = "None"
        self.current_motion = "Static Fit"
        self.bg_mode = "None"
        self.bg_alpha = 0.35
        self.manycam_bg_enabled = False
        self.manycam_chroma_enabled = False
        self.manycam_angle = 0.0
        self.manycam_zoom = 1.0
        self.manycam_pan_x = 0.0
        self.manycam_pan_y = 0.0
        self.manycam_flip_h = False
        self.manycam_flip_v = False
        self.manycam_preset = "Blur"
        self.img2vid_enabled = True
        self.img2vid_smile = True
        self.img2vid_hud = False
        self.live_cam_zoom = 1.0
        self.live_cam_pan_x = 0.0
        self.live_cam_pan_y = 0.0
        self.live_cam_rot = 0.0
        self.live_cam_fit_mode = "Auto Fit"
        self.live_cast_active = False

        self._build_ui()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.timer.start(int(1000 / FPS))

    def _build_ui(self):
        root_w = QWidget()
        self.setCentralWidget(root_w)
        root = QVBoxLayout(root_w)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(6)

        topbar = QFrame()
        topbar.setObjectName("TopBar")
        top = QHBoxLayout(topbar)
        brand = QLabel("3D AI Pro Cam")
        brand.setObjectName("BrandBadge")
        top.addWidget(brand)

        self.nav_btns = []
        for idx, name in enumerate(["Background", "IMG To VID", "3D Models", "Gallery", "CAM Effect", "LIVE CAM", "IDENTITY HUB"]):
            b = QPushButton(name)
            b.setCheckable(True)
            b.setChecked(idx == 0)
            b.clicked.connect(lambda _=False, i=idx: self._select_top(i))
            top.addWidget(b)
            self.nav_btns.append(b)

        top.addStretch()
        self.btn_cam = QPushButton("Webcam OFF")
        self.btn_cam.setCheckable(True)
        self.btn_cam.toggled.connect(self._toggle_cam)
        top.addWidget(self.btn_cam)

        self.cmb_vcam = QComboBox()
        self.cmb_vcam.addItems(["ManyCam (Auto)", "OBS Virtual Cam", "Auto Fallback"])
        self.cmb_vcam.setFixedWidth(145)
        self.cmb_vcam.currentTextChanged.connect(lambda t: self.status.setText(f"Virtual Cam Mode: {t}"))
        top.addWidget(self.cmb_vcam)

        self.btn_onair = QPushButton("ON AIR")
        self.btn_onair.setObjectName("OnAirBtn")
        self.btn_onair.setCheckable(True)
        self.btn_onair.toggled.connect(self._toggle_onair)
        top.addWidget(self.btn_onair)
        root.addWidget(topbar)

        mid = QHBoxLayout()
        mid.setSpacing(6)

        p_panel = QFrame()
        p_panel.setObjectName("Panel")
        p_lay = QVBoxLayout(p_panel)
        self.preview = QLabel()
        self.preview.setAlignment(Qt.AlignCenter)
        self.preview.setMinimumSize(540, 410)
        self.preview.setStyleSheet("background:#0f172a;border-radius:4px;")
        p_lay.addWidget(self.preview, 1)

        c_row = QHBoxLayout()
        for label, cb in [
            ("Load Photo", lambda: self._load_slot(self.active_slot)),
            ("Load Video", lambda: self._load_video_slot(self.active_slot)),
            ("Load BG", self._load_bg),
            ("Snapshot", self._snap),
        ]:
            btn = QPushButton(label)
            btn.clicked.connect(cb)
            c_row.addWidget(btn)
        self.btn_rec = QPushButton("REC")
        self.btn_rec.setCheckable(True)
        self.btn_rec.toggled.connect(self._toggle_rec)
        c_row.addWidget(self.btn_rec)
        p_lay.addLayout(c_row)
        mid.addWidget(p_panel, 4)

        g_panel = QFrame()
        g_panel.setObjectName("Panel")
        g_lay = QVBoxLayout(g_panel)
        g_lay.addWidget(QLabel("Scene Slots (Photo / Video - Click LIVE)"))
        grid = QGridLayout()
        for i in range(6):
            card = SlotCard(i, self._switch_slot, self._load_media_dialog)
            card.set_live(i == self.active_slot)
            self.slot_cards.append(card)
            grid.addWidget(card, i // 2, i % 2)
        g_lay.addLayout(grid)
        mid.addWidget(g_panel, 3)

        r_panel = QFrame()
        r_panel.setObjectName("Panel")
        r_lay = QVBoxLayout(r_panel)
        self.tabs = QTabWidget()
        self.tabs.addTab(self._tab_bg(), "BG")
        self.tabs.addTab(self._tab_motion(), "Motion")
        self.tabs.addTab(self._tab_ai(), "AI 3D")
        self.tabs.addTab(self._tab_livecam(), "Live Cam")
        self.tabs.addTab(self._tab_effects(), "FX")
        self.tabs.addTab(self._tab_id(), "ID Hub")
        r_lay.addWidget(self.tabs, 3)

        dock_box = QFrame()
        dock_box.setObjectName("Panel")
        dl = QVBoxLayout(dock_box)
        dl.setContentsMargins(6, 6, 6, 6)
        dl.setSpacing(4)

        top_sel = QHBoxLayout()
        lbl_sel = QLabel("Selected")
        lbl_sel.setStyleSheet("font-weight:700;color:#334155;")
        btn_clr_sel = QPushButton("x")
        btn_clr_sel.setFixedSize(22, 22)
        btn_clr_sel.clicked.connect(lambda: self._set_fx("Normal"))
        top_sel.addWidget(lbl_sel)
        top_sel.addStretch()
        top_sel.addWidget(btn_clr_sel)
        dl.addLayout(top_sel)

        lbl_fav = QLabel("Favorites")
        lbl_fav.setAlignment(Qt.AlignCenter)
        lbl_fav.setStyleSheet("font-weight:600;color:#475569;")
        dl.addWidget(lbl_fav)

        self.favs = QListWidget()
        self.favs.setMaximumHeight(92)
        self.favs.itemClicked.connect(lambda it: self._set_fx(it.text()))
        for f in ["Normal", "Mirror", "Sharpen", "HDR Enhance", "Cartoon"]:
            self.favs.addItem(QListWidgetItem(f))
        dl.addWidget(self.favs)

        self.lbl_dock_zoom = QLabel("Zoom / Size: 100%")
        dl.addWidget(self.lbl_dock_zoom)
        dock_z_row = QHBoxLayout()
        self.sl_dock_zoom = QSlider(Qt.Horizontal)
        self.sl_dock_zoom.setRange(35, 240)
        self.sl_dock_zoom.setValue(100)
        self.sl_dock_zoom.valueChanged.connect(self._dock_set_zoom)
        b_dz_p = QPushButton("+")
        b_dz_p.setFixedWidth(26)
        b_dz_p.clicked.connect(lambda: self.sl_dock_zoom.setValue(min(240, self.sl_dock_zoom.value() + 15)))
        b_dz_m = QPushButton("-")
        b_dz_m.setFixedWidth(26)
        b_dz_m.clicked.connect(lambda: self.sl_dock_zoom.setValue(max(35, self.sl_dock_zoom.value() - 15)))
        dock_z_row.addWidget(self.sl_dock_zoom, 1)
        dock_z_row.addWidget(b_dz_p)
        dock_z_row.addWidget(b_dz_m)
        dl.addLayout(dock_z_row)

        fit_row = QHBoxLayout()
        fit_row.addWidget(QLabel("Fit Mode:"))
        for lbl_f, mode_f in [("Auto", "Auto Fit"), ("Small", "Small"), ("Large", "Large")]:
            bf = QPushButton(lbl_f)
            bf.clicked.connect(lambda _=False, m=mode_f: self._lc_set_fit(m))
            fit_row.addWidget(bf)
        dl.addLayout(fit_row)

        pan_row = QGridLayout()
        self.sl_dock_x = QSlider(Qt.Horizontal)
        self.sl_dock_x.setRange(-100, 100)
        self.sl_dock_x.setValue(0)
        self.sl_dock_x.valueChanged.connect(lambda v: setattr(self, "live_cam_pan_x", v / 100.0))
        self.sl_dock_y = QSlider(Qt.Horizontal)
        self.sl_dock_y.setRange(-100, 100)
        self.sl_dock_y.setValue(0)
        self.sl_dock_y.valueChanged.connect(lambda v: setattr(self, "live_cam_pan_y", v / 100.0))
        self.sl_dock_rot = QSlider(Qt.Horizontal)
        self.sl_dock_rot.setRange(-180, 180)
        self.sl_dock_rot.setValue(0)
        self.sl_dock_rot.valueChanged.connect(self._lc_set_rot)
        pan_row.addWidget(QLabel("Pan X:"), 0, 0)
        pan_row.addWidget(self.sl_dock_x, 0, 1)
        pan_row.addWidget(QLabel("Pan Y:"), 1, 0)
        pan_row.addWidget(self.sl_dock_y, 1, 1)
        pan_row.addWidget(QLabel("Rotation:"), 2, 0)
        pan_row.addWidget(self.sl_dock_rot, 2, 1)
        dl.addLayout(pan_row)

        btn_dock_up = QPushButton("Upload Photo / Video")
        btn_dock_up.clicked.connect(lambda: self._load_media_dialog(self.active_slot))
        dl.addWidget(btn_dock_up)

        dock_cast_row = QHBoxLayout()
        self.btn_dock_cast = QPushButton("Live Cast: OFF")
        self.btn_dock_cast.setCheckable(True)
        self.btn_dock_cast.toggled.connect(self._toggle_live_cast)
        btn_dock_vcam = QPushButton("OBS / ManyCam Out")
        btn_dock_vcam.clicked.connect(lambda: self._start_vcam_output("auto"))
        dock_cast_row.addWidget(self.btn_dock_cast)
        dock_cast_row.addWidget(btn_dock_vcam)
        dl.addLayout(dock_cast_row)

        r_lay.addWidget(dock_box, 1)
        mid.addWidget(r_panel, 2)
        root.addLayout(mid, 1)

        b_panel = QFrame()
        b_panel.setObjectName("Panel")
        b_lay = QVBoxLayout(b_panel)
        b_lay.setSpacing(4)
        m_row = QHBoxLayout()
        for t in ["Image", "Audio", "Playlist", "Trans", "Text", "Draw", "Time"]:
            btn = QPushButton(t)
            btn.setFlat(True)
            m_row.addWidget(btn)
        m_row.addStretch()
        self.status = QLabel("Ready (v6 Photo + Video)")
        self.status.setStyleSheet("color:#15803d;font-weight:700;")
        m_row.addWidget(self.status)
        b_lay.addLayout(m_row)

        p_row = QHBoxLayout()
        self.btn_play = QPushButton("Pause")
        self.btn_play.clicked.connect(self._toggle_play)
        b_prev = QPushButton("Prev")
        b_prev.clicked.connect(lambda: self._switch_slot((self.active_slot - 1) % 6))
        b_next = QPushButton("Next")
        b_next.clicked.connect(lambda: self._switch_slot((self.active_slot + 1) % 6))
        self.btn_loop = QPushButton("Loop: ON")
        self.btn_loop.setCheckable(True)
        self.btn_loop.setChecked(True)
        self.btn_loop.toggled.connect(lambda v: (setattr(self, "loop_playlist", v), self.btn_loop.setText(f"Loop: {'ON' if v else 'OFF'}")))
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(0, 30)
        self.slider.sliderMoved.connect(self._seek_video)
        self.lbl_time = QLabel("0:00 / 0:30")
        self.vol_slider = QSlider(Qt.Horizontal)
        self.vol_slider.setRange(0, 100)
        self.vol_slider.setValue(80)
        self.vol_slider.setFixedWidth(90)
        for w in (self.btn_play, b_prev, b_next, self.btn_loop):
            p_row.addWidget(w)
        p_row.addWidget(self.slider, 1)
        p_row.addWidget(self.lbl_time)
        p_row.addWidget(QLabel("Vol"))
        p_row.addWidget(self.vol_slider)
        b_lay.addLayout(p_row)

        # Playlist tray matching the reference layout
        tray_row = QHBoxLayout()
        tray_row.setSpacing(8)
        self.tray_card = QFrame()
        self.tray_card.setStyleSheet("background:#f8fafc;border:1px solid #cbd5e1;border-radius:5px;padding:3px;")
        tl = QVBoxLayout(self.tray_card)
        tl.setContentsMargins(3, 3, 3, 3)
        tl.setSpacing(2)
        self.tray_thumb = QLabel("Slot 1")
        self.tray_thumb.setAlignment(Qt.AlignCenter)
        self.tray_thumb.setFixedSize(96, 56)
        self.tray_thumb.setStyleSheet("background:#e2e8f0;color:#334155;font-weight:700;border-radius:3px;")
        self.tray_label = QLabel("Active Media")
        self.tray_label.setAlignment(Qt.AlignCenter)
        self.tray_label.setStyleSheet("font-size:10px;font-weight:600;")
        tl.addWidget(self.tray_thumb)
        tl.addWidget(self.tray_label)
        tray_row.addWidget(self.tray_card)

        btn_tray_add = QPushButton("+ Add")
        btn_tray_add.setFixedSize(78, 78)
        btn_tray_add.clicked.connect(lambda: self._load_media_dialog(self.active_slot))
        tray_row.addWidget(btn_tray_add)
        tray_row.addStretch()
        b_lay.addLayout(tray_row)
        root.addWidget(b_panel)

    def _select_top(self, idx: int):
        for i, b in enumerate(self.nav_btns):
            b.setChecked(i == idx)
        if idx == 0:
            self.tabs.setCurrentIndex(0)
        elif idx == 1:
            self.tabs.setCurrentIndex(1)
            self._i2v_start_auto()
        elif idx == 2:
            self.tabs.setCurrentIndex(2)
        elif idx == 3:
            self.tabs.setCurrentIndex(1)
        elif idx == 4:
            self.tabs.setCurrentIndex(4)
            self.status.setText("CAM Effect: ManyCam + OBS FX & Live Cast")
        elif idx == 5:
            self.tabs.setCurrentIndex(3)
            self.status.setText("LIVE CAM Hub: Drop Photo/Video, Zoom & Fit")
        elif idx == 6:
            self.tabs.setCurrentIndex(5)
            self.status.setText("IDENTITY HUB: Live Branding & Profile")

    def _tab_bg(self):
        from PySide6.QtWidgets import QScrollArea

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        w = QWidget()
        l = QVBoxLayout(w)
        l.setSpacing(5)

        hdr = QLabel("MANYCAM VIRTUAL CAM SETUP")
        hdr.setStyleSheet("font-weight:700;color:#1d4ed8;")
        l.addWidget(hdr)

        self.cmb_mc_source = QComboBox()
        self.cmb_mc_source.addItems([f"Slot {i+1}" for i in range(6)] + ["Webcam"])
        self.cmb_mc_source.currentIndexChanged.connect(self._mc_select_source)
        l.addWidget(QLabel("Source Input:"))
        l.addWidget(self.cmb_mc_source)

        r_rot = QHBoxLayout()
        b_rot_l = QPushButton("Rotate Left")
        b_rot_l.clicked.connect(lambda: self._mc_rotate(-15.0))
        b_rot_r = QPushButton("Rotate Right")
        b_rot_r.clicked.connect(lambda: self._mc_rotate(15.0))
        r_rot.addWidget(b_rot_l)
        r_rot.addWidget(b_rot_r)
        l.addLayout(r_rot)

        r_flip = QHBoxLayout()
        b_fh = QPushButton("Flip H")
        b_fh.setCheckable(True)
        b_fh.toggled.connect(lambda v: setattr(self, "manycam_flip_h", v))
        b_fv = QPushButton("Flip V")
        b_fv.setCheckable(True)
        b_fv.toggled.connect(lambda v: setattr(self, "manycam_flip_v", v))
        r_flip.addWidget(b_fh)
        r_flip.addWidget(b_fv)
        l.addLayout(r_flip)

        self.lbl_mc_angle = QLabel("Angle: 0°")
        l.addWidget(self.lbl_mc_angle)
        self.sl_mc_angle = QSlider(Qt.Horizontal)
        self.sl_mc_angle.setRange(-180, 180)
        self.sl_mc_angle.setValue(0)
        self.sl_mc_angle.valueChanged.connect(self._mc_set_angle)
        l.addWidget(self.sl_mc_angle)

        self.lbl_mc_zoom = QLabel("Zoom: 100%")
        l.addWidget(self.lbl_mc_zoom)
        self.sl_mc_zoom = QSlider(Qt.Horizontal)
        self.sl_mc_zoom.setRange(50, 200)
        self.sl_mc_zoom.setValue(100)
        self.sl_mc_zoom.valueChanged.connect(self._mc_set_zoom)
        l.addWidget(self.sl_mc_zoom)

        r_pan = QHBoxLayout()
        self.sl_mc_pan_x = QSlider(Qt.Horizontal)
        self.sl_mc_pan_x.setRange(-100, 100)
        self.sl_mc_pan_x.setValue(0)
        self.sl_mc_pan_x.valueChanged.connect(lambda v: setattr(self, "manycam_pan_x", v / 100.0))
        self.sl_mc_pan_y = QSlider(Qt.Horizontal)
        self.sl_mc_pan_y.setRange(-100, 100)
        self.sl_mc_pan_y.setValue(0)
        self.sl_mc_pan_y.valueChanged.connect(lambda v: setattr(self, "manycam_pan_y", v / 100.0))
        r_pan.addWidget(QLabel("X"))
        r_pan.addWidget(self.sl_mc_pan_x)
        r_pan.addWidget(QLabel("Y"))
        r_pan.addWidget(self.sl_mc_pan_y)
        l.addLayout(r_pan)

        r_pre = QHBoxLayout()
        b_90l = QPushButton("90° L")
        b_90l.clicked.connect(lambda: self._mc_rotate(-90.0))
        b_90r = QPushButton("90° R")
        b_90r.clicked.connect(lambda: self._mc_rotate(90.0))
        b_rst = QPushButton("Center Fit")
        b_rst.clicked.connect(self._mc_reset_transform)
        r_pre.addWidget(b_90l)
        r_pre.addWidget(b_90r)
        r_pre.addWidget(b_rst)
        l.addLayout(r_pre)

        self.chk_mc_bg = QCheckBox("Virtual Background (ManyCam)")
        self.chk_mc_bg.toggled.connect(self._mc_toggle_bg)
        l.addWidget(self.chk_mc_bg)

        self.chk_mc_chroma = QCheckBox("Chroma Key (Green Screen)")
        self.chk_mc_chroma.toggled.connect(self._mc_toggle_chroma)
        l.addWidget(self.chk_mc_chroma)

        self.lbl_mc_blur = QLabel("Background Blur: 35%")
        l.addWidget(self.lbl_mc_blur)
        sl = QSlider(Qt.Horizontal)
        sl.setRange(0, 100)
        sl.setValue(35)
        sl.valueChanged.connect(self._mc_set_blur)
        l.addWidget(sl)

        r_bg_pre = QHBoxLayout()
        for label, mode in [("Blur", "Blur Background"), ("Solid", "Solid Color"), ("Custom", "Image Blend")]:
            btn = QPushButton(label)
            btn.clicked.connect(lambda _=False, m=mode: self._mc_set_bg_mode(m))
            r_bg_pre.addWidget(btn)
        l.addLayout(r_bg_pre)

        btn_load_bg = QPushButton("+ Add Custom BG")
        btn_load_bg.clicked.connect(self._load_bg)
        l.addWidget(btn_load_bg)

        r_out = QHBoxLayout()
        self.cmb_mc_res = QComboBox()
        self.cmb_mc_res.addItems(["640x480", "1280x720"])
        self.cmb_mc_res.currentTextChanged.connect(self._mc_set_res)
        self.cmb_mc_fps = QComboBox()
        self.cmb_mc_fps.addItems(["24 FPS", "30 FPS"])
        self.cmb_mc_fps.currentTextChanged.connect(self._mc_set_fps)
        r_out.addWidget(self.cmb_mc_res)
        r_out.addWidget(self.cmb_mc_fps)
        l.addLayout(r_out)

        l.addStretch()
        scroll.setWidget(w)
        return scroll

    def _mc_select_source(self, idx: int):
        if idx < 6:
            self._switch_slot(idx)
        else:
            if not self.use_webcam:
                self.btn_cam.setChecked(True)

    def _mc_rotate(self, delta: float):
        val = ((self.manycam_angle + delta + 180.0) % 360.0) - 180.0
        self.sl_mc_angle.setValue(int(round(val)))

    def _mc_set_angle(self, val: int):
        self.manycam_angle = float(val)
        self.lbl_mc_angle.setText(f"Angle: {val}°")

    def _mc_set_zoom(self, val: int):
        self.manycam_zoom = val / 100.0
        self.lbl_mc_zoom.setText(f"Zoom: {val}%")

    def _mc_reset_transform(self):
        self.manycam_flip_h = False
        self.manycam_flip_v = False
        self.sl_mc_angle.setValue(0)
        self.sl_mc_zoom.setValue(100)
        self.sl_mc_pan_x.setValue(0)
        self.sl_mc_pan_y.setValue(0)

    def _mc_toggle_bg(self, checked: bool):
        self.manycam_bg_enabled = checked
        if checked and self.bg_mode == "None":
            self.bg_mode = "Blur Background"
        elif not checked and not self.manycam_chroma_enabled:
            self.bg_mode = "None"

    def _mc_toggle_chroma(self, checked: bool):
        self.manycam_chroma_enabled = checked
        if checked:
            self.bg_mode = "Chroma Green Screen"
        elif self.manycam_bg_enabled:
            self.bg_mode = "Blur Background"
        else:
            self.bg_mode = "None"

    def _mc_set_blur(self, val: int):
        self.bg_alpha = val / 100.0
        self.lbl_mc_blur.setText(f"Background Blur: {val}%")

    def _mc_set_bg_mode(self, mode: str):
        self.manycam_bg_enabled = True
        self.bg_mode = mode
        if mode == "Image Blend" and self.bg_img is None:
            self._load_bg()

    def _mc_set_res(self, text: str):
        try:
            w_s, h_s = text.split("x")
            self.vcam.width = int(w_s)
            self.vcam.height = int(h_s)
            self.status.setText(f"ManyCam Output: {text}")
        except Exception:
            pass

    def _mc_set_fps(self, text: str):
        try:
            fps_val = int(text.split()[0])
            self.vcam.fps = fps_val
            self.timer.setInterval(max(15, int(1000 / fps_val)))
            self.status.setText(f"ManyCam FPS: {fps_val}")
        except Exception:
            pass

    def _apply_manycam_transform(self, frame: np.ndarray) -> np.ndarray:
        if frame is None or frame.size == 0:
            return frame
        out = frame
        if self.manycam_flip_h and self.manycam_flip_v:
            out = cv2.flip(out, -1)
        elif self.manycam_flip_h:
            out = cv2.flip(out, 1)
        elif self.manycam_flip_v:
            out = cv2.flip(out, 0)

        if (
            abs(self.manycam_angle) > 0.01
            or abs(self.manycam_zoom - 1.0) > 0.01
            or abs(self.manycam_pan_x) > 0.01
            or abs(self.manycam_pan_y) > 0.01
        ):
            h, w = out.shape[:2]
            cx, cy = w / 2.0, h / 2.0
            M = cv2.getRotationMatrix2D((cx, cy), self.manycam_angle, self.manycam_zoom)
            M[0, 2] += self.manycam_pan_x * (w * 0.25)
            M[1, 2] += self.manycam_pan_y * (h * 0.25)
            out = cv2.warpAffine(
                out,
                M,
                (w, h),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REFLECT_101,
            )
        return out

    def _tab_motion(self):
        from PySide6.QtWidgets import QScrollArea, QTextEdit

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        w = QWidget()
        l = QVBoxLayout(w)
        l.setSpacing(5)

        hdr = QLabel("IMG TO VID — AUTO LIVENESS & SMILE")
        hdr.setStyleSheet("font-weight:700;color:#1d4ed8;")
        l.addWidget(hdr)

        btn_pick = QPushButton("Upload Photo -> Auto Video")
        btn_pick.clicked.connect(self._i2v_pick_and_generate)
        l.addWidget(btn_pick)

        r_act = QHBoxLayout()
        btn_gen = QPushButton("Generate / Play")
        btn_gen.clicked.connect(self._i2v_start_auto)
        btn_exp = QPushButton("Export MP4")
        btn_exp.clicked.connect(self._i2v_export_mp4)
        r_act.addWidget(btn_gen)
        r_act.addWidget(btn_exp)
        l.addLayout(r_act)

        self.chk_i2v_smile = QCheckBox("Natural Smile (Auto)")
        self.chk_i2v_smile.setChecked(True)
        self.chk_i2v_smile.toggled.connect(lambda v: setattr(self, "img2vid_smile", v))
        l.addWidget(self.chk_i2v_smile)

        self.chk_live = QCheckBox("Auto Liveness Sequence (R/C/L/U/D)")
        self.chk_live.setChecked(True)
        self.chk_live.toggled.connect(lambda on: self.liveness.start(True, self.txt_i2v_prompt.toPlainText()) if on else self.liveness.stop())
        l.addWidget(self.chk_live)

        self.chk_i2v_hud = QCheckBox("Show Step HUD Text")
        self.chk_i2v_hud.setChecked(False)
        self.chk_i2v_hud.toggled.connect(lambda v: setattr(self, "img2vid_hud", v))
        l.addWidget(self.chk_i2v_hud)

        l.addWidget(QLabel("Smile Strength:"))
        sl_smile = QSlider(Qt.Horizontal)
        sl_smile.setRange(0, 100)
        sl_smile.setValue(65)
        sl_smile.valueChanged.connect(lambda v: setattr(self.liveness, "smile_intensity", v / 100.0))
        l.addWidget(sl_smile)

        l.addWidget(QLabel("Head Motion Intensity:"))
        sl_mot = QSlider(Qt.Horizontal)
        sl_mot.setRange(30, 180)
        sl_mot.setValue(100)
        sl_mot.valueChanged.connect(lambda v: setattr(self.liveness, "motion_strength", v / 100.0))
        l.addWidget(sl_mot)

        cb = QComboBox()
        cb.addItems(["Static Fit", "Orbit 3D", "Pan Right", "Pan Left", "Pan Up", "Pan Down", "Zoom Pulse", "Tilt Sway", "Rotate Left", "Rotate Right"])
        cb.currentTextChanged.connect(lambda t: setattr(self, "current_motion", t))
        l.addWidget(QLabel("Fallback 3D Motion:"))
        l.addWidget(cb)

        l.addWidget(QLabel("Auto Prompt:"))
        self.txt_i2v_prompt = QTextEdit()
        self.txt_i2v_prompt.setMaximumHeight(92)
        self.txt_i2v_prompt.setPlainText(self.liveness.DEFAULT_PROMPT)
        l.addWidget(self.txt_i2v_prompt)

        l.addStretch()
        scroll.setWidget(w)
        return scroll

    def _i2v_pick_and_generate(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Photo for IMG To VID",
            "",
            "Images (*.png *.jpg *.jpeg *.bmp *.webp)",
        )
        if not path:
            return
        self._apply_image_to_slot(self.active_slot, path)
        self._i2v_start_auto()

    def _i2v_start_auto(self):
        prompt = self.txt_i2v_prompt.toPlainText() if hasattr(self, "txt_i2v_prompt") else self.liveness.DEFAULT_PROMPT
        self.img2vid_enabled = True
        if hasattr(self, "chk_live"):
            self.chk_live.setChecked(True)
        self.liveness.start(True, prompt)
        self.playing = True
        self.btn_play.setText("Pause")
        self.status.setText("IMG To VID Running (Smile + R/C/L/U/D)")

    def _i2v_export_mp4(self):
        slot = self.slots[self.active_slot]
        if slot["img"] is None:
            QMessageBox.information(self, "IMG To VID", "আগে একটি ছবি লোড করুন।")
            return
        out = CAPTURES_DIR / f"img2vid_{int(time.time())}.mp4"
        writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), float(FPS), (OUT_W, OUT_H))
        if not writer.isOpened():
            QMessageBox.warning(self, "Export Error", "MP4 রাইটার চালু করা যায়নি।")
            return
        total_frames = FPS * 8
        saved_idx = self.liveness.idx
        saved_t = self.liveness.start_t
        self.liveness.start(True, self.txt_i2v_prompt.toPlainText() if hasattr(self, "txt_i2v_prompt") else self.liveness.DEFAULT_PROMPT)
        for i in range(total_frames):
            # Advance deterministic virtual time for smooth export
            self.liveness.start_t = time.monotonic() - (i / float(FPS))
            f = self.liveness.render_frame(
                slot["img"],
                OUT_W,
                OUT_H,
                show_hud=self.img2vid_hud,
                smile_enabled=self.img2vid_smile,
            )
            writer.write(f)
        writer.release()
        self.liveness.idx = saved_idx
        self.liveness.start_t = saved_t
        self.status.setText(f"Exported: {out.name}")
        QMessageBox.information(self, "IMG To VID", f"ভিডিও তৈরি হয়েছে:\n{out}")

    def _tab_ai(self):
        from PySide6.QtWidgets import QScrollArea

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        w = QWidget()
        l = QVBoxLayout(w)
        l.setSpacing(5)

        hdr = QLabel("3D MODELS & DEEPFAKE STUDIO")
        hdr.setStyleSheet("font-weight:700;color:#1d4ed8;")
        l.addWidget(hdr)

        # Self-contained Deepfake controls inside 3D Models
        df_box = QFrame()
        df_box.setObjectName("Panel")
        df_l = QVBoxLayout(df_box)
        df_l.setContentsMargins(6, 6, 6, 6)
        df_l.setSpacing(4)

        df_title = QLabel("DEEPFAKE AI (All-in-One)")
        df_title.setStyleSheet("font-weight:700;")
        df_l.addWidget(df_title)

        self.lbl_face = QLabel("Source Face: None")
        self.lbl_face.setStyleSheet("font-size:11px;color:#475569;")
        df_l.addWidget(self.lbl_face)

        row_face = QHBoxLayout()
        btn_load_face = QPushButton("Load Face")
        btn_load_face.clicked.connect(self._load_deepfake_face)
        btn_clear_face = QPushButton("Clear")
        btn_clear_face.clicked.connect(self._clear_deepfake_face)
        row_face.addWidget(btn_load_face)
        row_face.addWidget(btn_clear_face)
        df_l.addLayout(row_face)

        row_df_modes = QHBoxLayout()
        for label, mode in [
            ("Face Swap", "Deepfake Face Swap"),
            ("Morph", "Deepfake Morph Blend"),
            ("Mask", "Deepfake Mask Overlay"),
        ]:
            b = QPushButton(label)
            b.clicked.connect(lambda _=False, m=mode: self._set_ai_mode(m))
            row_df_modes.addWidget(b)
        df_l.addLayout(row_df_modes)

        self.lbl_swap_blend = QLabel("Swap Blend: 85%")
        df_l.addWidget(self.lbl_swap_blend)
        sl_swap = QSlider(Qt.Horizontal)
        sl_swap.setRange(10, 100)
        sl_swap.setValue(85)
        sl_swap.valueChanged.connect(self._set_swap_strength)
        df_l.addWidget(sl_swap)

        btn_df_reset = QPushButton("Reset AI / Off")
        btn_df_reset.clicked.connect(lambda: self._set_ai_mode("None"))
        df_l.addWidget(btn_df_reset)
        l.addWidget(df_box)

        # Quick 3D / Liveness & Transform shortcuts inside 3D Models
        box_3d = QFrame()
        box_3d.setObjectName("Panel")
        l_3d = QVBoxLayout(box_3d)
        l_3d.setContentsMargins(6, 6, 6, 6)
        l_3d.setSpacing(4)
        l_3d.addWidget(QLabel("3D Head Pose & Smile"))

        row_pose = QHBoxLayout()
        b_p_left = QPushButton("Left")
        b_p_left.clicked.connect(lambda: self._mc_rotate(-15.0))
        b_p_right = QPushButton("Right")
        b_p_right.clicked.connect(lambda: self._mc_rotate(15.0))
        b_p_reset = QPushButton("Center")
        b_p_reset.clicked.connect(self._mc_reset_transform)
        row_pose.addWidget(b_p_left)
        row_pose.addWidget(b_p_right)
        row_pose.addWidget(b_p_reset)
        l_3d.addLayout(row_pose)

        row_live = QHBoxLayout()
        b_auto_seq = QPushButton("Auto Verify + Smile")
        b_auto_seq.clicked.connect(self._i2v_start_auto)
        b_exp_mp4 = QPushButton("Export MP4")
        b_exp_mp4.clicked.connect(self._i2v_export_mp4)
        row_live.addWidget(b_auto_seq)
        row_live.addWidget(b_exp_mp4)
        l_3d.addLayout(row_live)
        l.addWidget(box_3d)

        # All AI / 3D model presets
        seen = set()
        for m in AI_MODELS:
            if m in seen:
                continue
            seen.add(m)
            b = QPushButton(m)
            b.clicked.connect(lambda _=False, mode=m: self._set_ai_mode(mode))
            l.addWidget(b)

        l.addStretch()
        scroll.setWidget(w)
        return scroll

    def _set_ai_mode(self, mode: str):
        self.current_ai = mode
        self.status.setText(f"AI Mode: {mode}")

    def _set_swap_strength(self, val: int):
        self.ai_engine.swap_strength = val / 100.0
        if hasattr(self, "lbl_swap_blend"):
            self.lbl_swap_blend.setText(f"Swap Blend: {val}%")
        self.status.setText(f"Deepfake Blend: {val}%")

    def _load_deepfake_face(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Source Face Photo",
            "",
            "Images (*.png *.jpg *.jpeg *.bmp *.webp)",
        )
        if not path:
            return
        img = cv2.imread(path)
        if img is not None:
            self.ai_engine.set_source_face(img)
            self.lbl_face.setText(f"Face: {Path(path).name[:18]}")
            self.current_ai = "Deepfake Face Swap"
            self.status.setText("Deepfake Face Swap Ready")

    def _clear_deepfake_face(self):
        self.ai_engine.set_source_face(None)
        self.lbl_face.setText("Source Face: None")
        if self.current_ai in {"Deepfake Face Swap", "Deepfake Morph Blend", "Deepfake Mask Overlay"}:
            self.current_ai = "None"
        self.status.setText("Source Face Cleared")

    def _tab_livecam(self):
        from PySide6.QtWidgets import QScrollArea

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        w = QWidget()
        l = QVBoxLayout(w)
        l.setSpacing(5)

        hdr = QLabel("LIVE CAM — PHOTO / VIDEO VERIFY")
        hdr.setStyleSheet("font-weight:700;color:#15803d;")
        l.addWidget(hdr)

        row_up = QHBoxLayout()
        b_photo = QPushButton("Drop / Load Photo")
        b_photo.clicked.connect(lambda: self._load_slot(self.active_slot))
        b_vid = QPushButton("Upload Video")
        b_vid.clicked.connect(lambda: self._load_video_slot(self.active_slot))
        row_up.addWidget(b_photo)
        row_up.addWidget(b_vid)
        l.addLayout(row_up)

        row_fit = QHBoxLayout()
        for label, mode in [("Auto Fit", "Auto Fit"), ("Small (-)", "Small"), ("Large (+)", "Large")]:
            btn = QPushButton(label)
            btn.clicked.connect(lambda _=False, m=mode: self._lc_set_fit(m))
            row_fit.addWidget(btn)
        l.addLayout(row_fit)

        self.lbl_lc_zoom = QLabel("Zoom / Size: 100%")
        l.addWidget(self.lbl_lc_zoom)
        self.sl_lc_zoom = QSlider(Qt.Horizontal)
        self.sl_lc_zoom.setRange(35, 240)
        self.sl_lc_zoom.setValue(100)
        self.sl_lc_zoom.valueChanged.connect(self._lc_set_zoom)
        l.addWidget(self.sl_lc_zoom)

        row_z = QHBoxLayout()
        b_zm = QPushButton("Zoom -")
        b_zm.clicked.connect(lambda: self.sl_lc_zoom.setValue(max(35, self.sl_lc_zoom.value() - 15)))
        b_zp = QPushButton("Zoom +")
        b_zp.clicked.connect(lambda: self.sl_lc_zoom.setValue(min(240, self.sl_lc_zoom.value() + 15)))
        b_zr = QPushButton("Reset")
        b_zr.clicked.connect(self._lc_reset)
        row_z.addWidget(b_zm)
        row_z.addWidget(b_zp)
        row_z.addWidget(b_zr)
        l.addLayout(row_z)

        l.addWidget(QLabel("Position X / Y:"))
        row_xy = QHBoxLayout()
        self.sl_lc_x = QSlider(Qt.Horizontal)
        self.sl_lc_x.setRange(-100, 100)
        self.sl_lc_x.setValue(0)
        self.sl_lc_x.valueChanged.connect(lambda v: setattr(self, "live_cam_pan_x", v / 100.0))
        self.sl_lc_y = QSlider(Qt.Horizontal)
        self.sl_lc_y.setRange(-100, 100)
        self.sl_lc_y.setValue(0)
        self.sl_lc_y.valueChanged.connect(lambda v: setattr(self, "live_cam_pan_y", v / 100.0))
        row_xy.addWidget(QLabel("X"))
        row_xy.addWidget(self.sl_lc_x)
        row_xy.addWidget(QLabel("Y"))
        row_xy.addWidget(self.sl_lc_y)
        l.addLayout(row_xy)

        self.lbl_lc_rot = QLabel("Rotate: 0°")
        l.addWidget(self.lbl_lc_rot)
        self.sl_lc_rot = QSlider(Qt.Horizontal)
        self.sl_lc_rot.setRange(-180, 180)
        self.sl_lc_rot.setValue(0)
        self.sl_lc_rot.valueChanged.connect(self._lc_set_rot)
        l.addWidget(self.sl_lc_rot)

        row_air = QHBoxLayout()
        b_onair = QPushButton("Toggle ON AIR")
        b_onair.clicked.connect(lambda: self.btn_onair.setChecked(not self.btn_onair.isChecked()))
        b_cam = QPushButton("Toggle Webcam")
        b_cam.clicked.connect(lambda: self.btn_cam.setChecked(not self.btn_cam.isChecked()))
        row_air.addWidget(b_onair)
        row_air.addWidget(b_cam)
        l.addLayout(row_air)

        l.addStretch()
        scroll.setWidget(w)
        return scroll

    def _lc_set_fit(self, mode: str):
        self.live_cam_fit_mode = mode
        if mode == "Auto Fit":
            self.sl_lc_zoom.setValue(100)
        elif mode == "Small":
            self.sl_lc_zoom.setValue(65)
        elif mode == "Large":
            self.sl_lc_zoom.setValue(145)
        self.status.setText(f"Live Cam Fit: {mode}")

    def _dock_set_zoom(self, val: int):
        self._lc_set_zoom(val)
        if hasattr(self, "lbl_dock_zoom"):
            self.lbl_dock_zoom.setText(f"Zoom / Size: {val}%")
        if hasattr(self, "sl_lc_zoom") and self.sl_lc_zoom.value() != val:
            self.sl_lc_zoom.blockSignals(True)
            self.sl_lc_zoom.setValue(val)
            self.sl_lc_zoom.blockSignals(False)

    def _lc_set_zoom(self, val: int):
        self.live_cam_zoom = val / 100.0
        if hasattr(self, "lbl_lc_zoom"):
            self.lbl_lc_zoom.setText(f"Zoom / Size: {val}%")

    def _lc_set_rot(self, val: int):
        self.live_cam_rot = float(val)
        if hasattr(self, "lbl_lc_rot"):
            self.lbl_lc_rot.setText(f"Rotate: {val}°")

    def _lc_reset(self):
        self.live_cam_fit_mode = "Auto Fit"
        self.sl_lc_zoom.setValue(100)
        self.sl_lc_x.setValue(0)
        self.sl_lc_y.setValue(0)
        self.sl_lc_rot.setValue(0)

    def _apply_livecam_transform(self, frame: np.ndarray) -> np.ndarray:
        if frame is None or frame.size == 0:
            return frame
        if (
            abs(self.live_cam_zoom - 1.0) < 0.01
            and abs(self.live_cam_pan_x) < 0.01
            and abs(self.live_cam_pan_y) < 0.01
            and abs(self.live_cam_rot) < 0.01
        ):
            return frame
        h, w = frame.shape[:2]
        cx, cy = w / 2.0, h / 2.0
        M = cv2.getRotationMatrix2D((cx, cy), self.live_cam_rot, self.live_cam_zoom)
        M[0, 2] += self.live_cam_pan_x * (w * 0.30)
        M[1, 2] += self.live_cam_pan_y * (h * 0.30)
        border = cv2.BORDER_CONSTANT if self.live_cam_zoom < 0.98 else cv2.BORDER_REFLECT_101
        return cv2.warpAffine(frame, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=border, borderValue=(15, 23, 42))

    def _tab_effects(self):
        from PySide6.QtWidgets import QScrollArea

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        w = QWidget()
        l = QVBoxLayout(w)
        l.setSpacing(5)

        hdr = QLabel("CAM EFFECT — MANYCAM + OBS + LIVE CAST")
        hdr.setStyleSheet("font-weight:700;color:#1d4ed8;")
        l.addWidget(hdr)

        # Live Cast toggle + OBS / ManyCam Virtual Cam Output
        box_cast = QFrame()
        box_cast.setObjectName("Panel")
        cl = QVBoxLayout(box_cast)
        cl.setContentsMargins(6, 6, 6, 6)
        cl.setSpacing(4)

        self.btn_live_cast = QPushButton("Live Cast: OFF (Click to ON)")
        self.btn_live_cast.setCheckable(True)
        self.btn_live_cast.toggled.connect(self._toggle_live_cast)
        cl.addWidget(self.btn_live_cast)

        cl.addWidget(QLabel("Virtual Cam Output (Webcam):"))
        row_vcam = QHBoxLayout()
        b_obs_out = QPushButton("OBS Cam Out")
        b_obs_out.clicked.connect(lambda: self._start_vcam_output("obs"))
        b_mc_out = QPushButton("ManyCam Out")
        b_mc_out.clicked.connect(lambda: self._start_vcam_output("manycam"))
        b_stop_out = QPushButton("Stop Cam")
        b_stop_out.clicked.connect(self._stop_vcam_output)
        row_vcam.addWidget(b_obs_out)
        row_vcam.addWidget(b_mc_out)
        row_vcam.addWidget(b_stop_out)
        cl.addLayout(row_vcam)
        l.addWidget(box_cast)

        # ManyCam Effects
        l.addWidget(QLabel("ManyCam Effects:"))
        g_mc = QGridLayout()
        for i, eff in enumerate(MANYCAMEFFECTS):
            b = QPushButton(eff)
            b.clicked.connect(lambda _=False, mode=eff: self._set_fx(mode))
            g_mc.addWidget(b, i // 2, i % 2)
        l.addLayout(g_mc)

        # OBS Studio Effects
        l.addWidget(QLabel("OBS Studio Effects:"))
        g_obs = QGridLayout()
        for i, eff in enumerate(OBS_EFFECTS):
            b = QPushButton(eff)
            b.clicked.connect(lambda _=False, mode=eff: self._set_fx(mode))
            g_obs.addWidget(b, i // 2, i % 2)
        l.addLayout(g_obs)

        # Standard Effects
        l.addWidget(QLabel("Standard Effects:"))
        g_std = QGridLayout()
        std_list = [e for e in EFFECT_LIST if e not in MANYCAMEFFECTS and e not in OBS_EFFECTS]
        for i, eff in enumerate(std_list):
            b = QPushButton(eff)
            b.clicked.connect(lambda _=False, mode=eff: self._set_fx(mode))
            g_std.addWidget(b, i // 2, i % 2)
        l.addLayout(g_std)

        l.addStretch()
        scroll.setWidget(w)
        return scroll

    def _set_fx(self, mode: str):
        self.current_effect = mode
        self.status.setText(f"FX Active: {mode}")

    def _toggle_live_cast(self, checked: bool):
        self.live_cast_active = checked
        if checked:
            if hasattr(self, "btn_live_cast"):
                self.btn_live_cast.blockSignals(True)
                self.btn_live_cast.setChecked(True)
                self.btn_live_cast.setText("Live Cast: ON (Casting)")
                self.btn_live_cast.blockSignals(False)
            if hasattr(self, "btn_dock_cast"):
                self.btn_dock_cast.blockSignals(True)
                self.btn_dock_cast.setChecked(True)
                self.btn_dock_cast.setText("Live Cast: ON")
                self.btn_dock_cast.blockSignals(False)
            if not self.btn_onair.isChecked():
                self.btn_onair.setChecked(True)
            self.status.setText("Live Cast ON -> Streaming to Virtual Webcam")
        else:
            if hasattr(self, "btn_live_cast"):
                self.btn_live_cast.blockSignals(True)
                self.btn_live_cast.setChecked(False)
                self.btn_live_cast.setText("Live Cast: OFF (Click to ON)")
                self.btn_live_cast.blockSignals(False)
            if hasattr(self, "btn_dock_cast"):
                self.btn_dock_cast.blockSignals(True)
                self.btn_dock_cast.setChecked(False)
                self.btn_dock_cast.setText("Live Cast: OFF")
                self.btn_dock_cast.blockSignals(False)
            self.status.setText("Live Cast OFF")

    def _start_vcam_output(self, target: str):
        if hasattr(self, "cmb_vcam"):
            idx = 1 if target == "obs" else 0
            self.cmb_vcam.setCurrentIndex(idx)
        ok, msg = self.vcam.start(preferred=target)
        if ok:
            self.live_cast_active = True
            if hasattr(self, "btn_live_cast"):
                self.btn_live_cast.blockSignals(True)
                self.btn_live_cast.setChecked(True)
                self.btn_live_cast.setText("Live Cast: ON (Casting)")
                self.btn_live_cast.blockSignals(False)
            self.btn_onair.blockSignals(True)
            self.btn_onair.setChecked(True)
            self.btn_onair.setText(f"ON AIR ({target.upper()})")
            self.btn_onair.blockSignals(False)
            self.status.setText(f"Webcam Output Active: {self.vcam.backend_name}")
        else:
            QMessageBox.warning(self, "Virtual Cam Output", msg)

    def _stop_vcam_output(self):
        self.vcam.stop()
        self.live_cast_active = False
        if hasattr(self, "btn_live_cast"):
            self.btn_live_cast.blockSignals(True)
            self.btn_live_cast.setChecked(False)
            self.btn_live_cast.setText("Live Cast: OFF (Click to ON)")
            self.btn_live_cast.blockSignals(False)
        self.btn_onair.blockSignals(True)
        self.btn_onair.setChecked(False)
        self.btn_onair.setText("ON AIR")
        self.btn_onair.blockSignals(False)
        self.status.setText("Virtual Cam Output Stopped")

    def _tab_id(self):
        from PySide6.QtWidgets import QScrollArea

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        w = QWidget()
        l = QVBoxLayout(w)
        l.setSpacing(6)

        hdr = QLabel("IDENTITY HUB — LIVE BRANDING & PROFILE")
        hdr.setStyleSheet("font-weight:700;color:#1d4ed8;")
        l.addWidget(hdr)

        # 1. Multi-Profile Switcher
        prof_box = QFrame()
        prof_box.setObjectName("Panel")
        pl = QVBoxLayout(prof_box)
        pl.setContentsMargins(6, 6, 6, 6)
        pl.addWidget(QLabel("1. Multi-Profile Switcher:"))
        self.cmb_profile = QComboBox()
        self.cmb_profile.addItems(["Work / Meeting", "Live Stream", "Client Demo", "Custom"])
        self.cmb_profile.currentTextChanged.connect(self._load_selected_profile)
        pl.addWidget(self.cmb_profile)

        self.ed_name = QLineEdit()
        self.ed_name.setPlaceholderText("Display Name (e.g. Priya Music TV)")
        self.ed_role = QLineEdit()
        self.ed_role.setPlaceholderText("Role / Subtitle (e.g. Creator & Host)")
        self.ed_top = QLineEdit()
        self.ed_top.setPlaceholderText("Top Banner / Social Handle")
        pl.addWidget(self.ed_name)
        pl.addWidget(self.ed_role)
        pl.addWidget(self.ed_top)

        row_p = QHBoxLayout()
        btn_save_p = QPushButton("Save Profile")
        btn_save_p.clicked.connect(self._save_profile)
        btn_load_p = QPushButton("Reload")
        btn_load_p.clicked.connect(lambda: self._load_selected_profile(self.cmb_profile.currentText()))
        row_p.addWidget(btn_save_p)
        row_p.addWidget(btn_load_p)
        pl.addLayout(row_p)
        l.addWidget(prof_box)

        # 2. Stylish Lower-Third Badge
        badge_box = QFrame()
        badge_box.setObjectName("Panel")
        bl = QVBoxLayout(badge_box)
        bl.setContentsMargins(6, 6, 6, 6)
        bl.addWidget(QLabel("2. Lower-Third Badge Style:"))
        self.chk_badge = QCheckBox("Show Lower-Third Badge")
        bl.addWidget(self.chk_badge)
        self.cmb_badge_theme = QComboBox()
        self.cmb_badge_theme.addItems(["Blue Corporate", "Minimal Dark", "Neon Live", "Classic Slate"])
        self.cmb_badge_theme.currentTextChanged.connect(lambda t: self.status.setText(f"Badge Theme: {t}"))
        bl.addWidget(self.cmb_badge_theme)
        l.addWidget(badge_box)

        # 4. Session Status & Live Clock
        stat_box = QFrame()
        stat_box.setObjectName("Panel")
        sl = QVBoxLayout(stat_box)
        sl.setContentsMargins(6, 6, 6, 6)
        sl.addWidget(QLabel("4. Session Status & Live Clock:"))
        self.chk_live_clock = QCheckBox("Show Date & Time")
        self.chk_live_pill = QCheckBox("Show LIVE Status Pill")
        sl.addWidget(self.chk_live_clock)
        sl.addWidget(self.chk_live_pill)
        l.addWidget(stat_box)

        l.addStretch()
        scroll.setWidget(w)
        return scroll

    def _load_selected_profile(self, prof_name: str):
        safe_name = prof_name.lower().replace(" / ", "_").replace(" ", "_")
        pfile = PROFILES_DIR / f"{safe_name}.json"
        if not pfile.exists():
            pfile = PROFILES_DIR / "profile.json"
        if pfile.exists():
            try:
                data = json.loads(pfile.read_text(encoding="utf-8"))
                self.ed_name.setText(data.get("name", ""))
                self.ed_role.setText(data.get("role", ""))
                self.ed_top.setText(data.get("top", ""))
                self.status.setText(f"Loaded Profile: {prof_name}")
            except Exception:
                pass

    def _apply_branding_overlays(self, frame: np.ndarray) -> np.ndarray:
        out = frame
        h, w = out.shape[:2]
        # LIVE pill
        if hasattr(self, "chk_live_pill") and self.chk_live_pill.isChecked():
            cv2.rectangle(out, (16, 14), (96, 40), (220, 38, 38), -1)
            cv2.circle(out, (30, 27), 5, (255, 255, 255), -1)
            cv2.putText(out, "LIVE", (42, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)

        # Live Date & Time
        if hasattr(self, "chk_live_clock") and self.chk_live_clock.isChecked():
            ts = time.strftime("%Y-%m-%d %H:%M:%S")
            cv2.rectangle(out, (w - 205, 14), (w - 14, 40), (15, 23, 42), -1)
            cv2.putText(out, ts, (w - 196, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (241, 245, 249), 1, cv2.LINE_AA)
        return out

    def _release_video(self):
        if self.video_cap is not None:
            try:
                self.video_cap.release()
            except Exception:
                pass
            self.video_cap = None
        self.video_path = None
        self.video_total_frames = 0
        self.video_frame_idx = 0
        self.last_video_frame = None

    def _open_video_file(self, path: str) -> bool:
        self._release_video()
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            return False
        self.video_cap = cap
        self.video_path = path
        self.video_total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or FPS)
        self.video_fps = fps if fps > 0 else float(FPS)
        self.video_frame_idx = 0
        dur = max(1, int(self.video_total_frames / self.video_fps)) if self.video_total_frames > 0 else 30
        self.slider.setRange(0, dur)
        self.slider.setValue(0)
        self.lbl_time.setText(f"0:00 / {dur // 60}:{dur % 60:02d}")
        return True

    def _seek_video(self, sec: int):
        if self.video_cap is not None and self.video_total_frames > 0:
            target = int(sec * self.video_fps)
            self.video_cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, min(self.video_total_frames - 1, target)))
            self.video_frame_idx = target

    def _switch_slot(self, idx: int):
        self.active_slot = idx
        slot = self.slots[idx]
        if slot["type"] == "video" and slot["path"] and os.path.exists(slot["path"]):
            self._open_video_file(slot["path"])
        else:
            self._release_video()
            self.slider.setRange(0, 30)
        for i, c in enumerate(self.slot_cards):
            c.set_live(i == idx)
        if hasattr(self, "tray_label"):
            self.tray_label.setText(slot.get("name", f"Slot {idx + 1}")[:14])
        if hasattr(self, "tray_thumb"):
            if slot.get("img") is not None:
                self.tray_thumb.setPixmap(bgr_to_pixmap(slot["img"], 96, 56))
            else:
                self.tray_thumb.setPixmap(QPixmap())
                self.tray_thumb.setText(f"Slot {idx + 1}")
        self.status.setText(f"LIVE Slot {idx + 1} ({slot['type'].upper()})")

    def _toggle_play(self):
        self.playing = not self.playing
        self.btn_play.setText("Pause" if self.playing else "Play")

    def _load_media_dialog(self, idx: int):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Photo or Video",
            "",
            "Media Files (*.png *.jpg *.jpeg *.bmp *.webp *.mp4 *.avi *.mov *.mkv *.webm);;Images (*.png *.jpg *.jpeg *.bmp *.webp);;Videos (*.mp4 *.avi *.mov *.mkv *.webm)",
        )
        if not path:
            return
        ext = Path(path).suffix.lower()
        if ext in {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}:
            self._apply_video_to_slot(idx, path)
        else:
            self._apply_image_to_slot(idx, path)

    def _load_slot(self, idx: int):
        path, _ = QFileDialog.getOpenFileName(self, "Select Photo", "", "Images (*.png *.jpg *.jpeg *.bmp *.webp)")
        if path:
            self._apply_image_to_slot(idx, path)

    def _load_video_slot(self, idx: int):
        path, _ = QFileDialog.getOpenFileName(self, "Select Video", "", "Videos (*.mp4 *.avi *.mov *.mkv *.webm *.m4v)")
        if path:
            self._apply_video_to_slot(idx, path)

    def _apply_image_to_slot(self, idx: int, path: str):
        img = cv2.imread(path)
        if img is not None:
            name = Path(path).stem
            self.slots[idx] = {"type": "image", "img": img, "path": path, "name": name}
            self.slot_cards[idx].set_image(img, name, media_type="image")
            self._switch_slot(idx)

    def _apply_video_to_slot(self, idx: int, path: str):
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            QMessageBox.warning(self, "Video Error", "ভিডিও ফাইলটি খোলা যায়নি।")
            return
        ok, thumb = cap.read()
        cap.release()
        if not ok or thumb is None:
            thumb = make_standby("VIDEO", Path(path).name[:18])
        name = Path(path).stem
        self.slots[idx] = {"type": "video", "img": thumb, "path": path, "name": name}
        self.slot_cards[idx].set_image(thumb, name, media_type="video")
        self._switch_slot(idx)

    def _load_bg(self):
        path, _ = QFileDialog.getOpenFileName(self, "Select Background", "", "Images (*.png *.jpg *.jpeg *.bmp)")
        if path:
            img = cv2.imread(path)
            if img is not None:
                self.bg_img = img
                self.status.setText("Background Loaded")

    def _toggle_cam(self, checked: bool):
        if checked:
            cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
            if not cap.isOpened():
                cap = cv2.VideoCapture(0)
            if cap.isOpened():
                try:
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, OUT_W)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, OUT_H)
                    cap.set(cv2.CAP_PROP_FPS, FPS)
                except Exception:
                    pass
                self.cap = cap
                self.use_webcam = True
                self.cam_fail_count = 0
                self.btn_cam.setText("Webcam ON")
            else:
                self.btn_cam.setChecked(False)
                QMessageBox.information(self, "Webcam", "ওয়েবক্যাম পাওয়া যায়নি। Slot-এ ছবি বা ভিডিও লোড করুন।")
        else:
            self.use_webcam = False
            self.cam_fail_count = 0
            if self.cap is not None:
                try:
                    self.cap.release()
                except Exception:
                    pass
                self.cap = None
            self.btn_cam.setText("Webcam OFF")

    def _toggle_onair(self, checked: bool):
        if checked:
            mode = self.cmb_vcam.currentText() if hasattr(self, "cmb_vcam") else "ManyCam (Auto)"
            pref = "manycam" if "ManyCam" in mode else ("obs" if "OBS" in mode else "auto")
            ok, msg = self.vcam.start(preferred=pref)
            if ok:
                short_tag = "MANYCAM" if "ManyCam" in mode else "LIVE"
                self.btn_onair.setText(f"ON AIR ({short_tag})")
                self.status.setText(f"ON AIR: {self.vcam.backend_name}")
            else:
                self.btn_onair.blockSignals(True)
                self.btn_onair.setChecked(False)
                self.btn_onair.blockSignals(False)
                self.btn_onair.setText("ON AIR")
                QMessageBox.warning(self, "Virtual Camera", msg)
        else:
            self.vcam.stop()
            self.btn_onair.setText("ON AIR")
            self.status.setText("Virtual Cam Stopped")

    def _snap(self):
        out = CAPTURES_DIR / f"snap_{int(time.time())}.png"
        cv2.imwrite(str(out), self.current_frame)
        self.status.setText(f"Saved: {out.name}")

    def _toggle_rec(self, checked: bool):
        if checked:
            out = CAPTURES_DIR / f"rec_{int(time.time())}.mp4"
            w = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), float(FPS), (OUT_W, OUT_H))
            if w.isOpened():
                self.writer = w
                self.recording = True
                self.btn_rec.setText("STOP")
            else:
                self.btn_rec.setChecked(False)
        else:
            self.recording = False
            if self.writer is not None:
                try:
                    self.writer.release()
                except Exception:
                    pass
                self.writer = None
            self.btn_rec.setText("REC")

    def _save_profile(self):
        data = {"name": self.ed_name.text().strip(), "role": self.ed_role.text().strip(), "top": self.ed_top.text().strip()}
        (PROFILES_DIR / "profile.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        if hasattr(self, "cmb_profile"):
            safe_name = self.cmb_profile.currentText().lower().replace(" / ", "_").replace(" ", "_")
            (PROFILES_DIR / f"{safe_name}.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        self.status.setText("Profile Saved")

    def _tick(self):
        if self._in_tick:
            return
        self._in_tick = True
        try:
            frame = None
            if self.use_webcam and self.cap is not None:
                ok, cf = self.cap.read()
                if ok and cf is not None:
                    self.cam_fail_count = 0
                    frame = cv2.resize(cf, (OUT_W, OUT_H), interpolation=cv2.INTER_LINEAR)
                else:
                    self.cam_fail_count += 1
                    if self.cam_fail_count >= 15:
                        self.use_webcam = False
                        try:
                            self.cap.release()
                        except Exception:
                            pass
                        self.cap = None
                        self.btn_cam.blockSignals(True)
                        self.btn_cam.setChecked(False)
                        self.btn_cam.blockSignals(False)
                        self.btn_cam.setText("Webcam OFF")
                        self.status.setText("Webcam disconnected (auto-reset)")

            if frame is None:
                slot = self.slots[self.active_slot]
                if slot["type"] == "video" and self.video_cap is not None:
                    if self.playing:
                        ok, vf = self.video_cap.read()
                        if not ok or vf is None:
                            if self.loop_playlist:
                                self.video_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                                self.video_frame_idx = 0
                                ok, vf = self.video_cap.read()
                            else:
                                vf = self.last_video_frame
                        if ok and vf is not None:
                            self.last_video_frame = cv2.resize(vf, (OUT_W, OUT_H))
                            self.video_frame_idx += 1
                            cur_sec = int(self.video_frame_idx / max(1.0, self.video_fps))
                            tot_sec = max(1, int(self.video_total_frames / max(1.0, self.video_fps))) if self.video_total_frames > 0 else 30
                            self.slider.setValue(min(self.slider.maximum(), cur_sec))
                            self.lbl_time.setText(f"{cur_sec // 60}:{cur_sec % 60:02d} / {tot_sec // 60}:{tot_sec % 60:02d}")
                    frame = self.last_video_frame if self.last_video_frame is not None else slot["img"]
                elif slot["type"] == "image" and slot["img"] is not None:
                    if self.playing:
                        self.phase += 0.05
                        sec = int(self.phase) % 31
                        self.slider.setValue(sec)
                        self.lbl_time.setText(f"0:{sec:02d} / 0:30")
                    if self.chk_live.isChecked() or self.img2vid_enabled:
                        if not self.liveness.active:
                            self.liveness.start(True)
                        frame = self.liveness.render_frame(
                            slot["img"],
                            OUT_W,
                            OUT_H,
                            show_hud=self.img2vid_hud,
                            smile_enabled=self.img2vid_smile,
                        )
                    else:
                        frame = animate_image_to_frame(slot["img"], self.current_motion, self.phase, OUT_W, OUT_H)
                else:
                    frame = make_standby(f"SLOT {self.active_slot + 1}", "Click Load Photo or Load Video")

            frame = self._apply_manycam_transform(frame)
            frame = self._apply_livecam_transform(frame)
            frame = apply_background(frame, self.bg_img, self.bg_mode, self.bg_alpha)
            frame = self.ai_engine.process(frame, self.current_ai)
            frame = apply_effect(frame, self.current_effect)
            if self.ed_top.text().strip():
                frame = draw_text_overlay(frame, self.ed_top.text().strip())
            if self.chk_badge.isChecked():
                frame = draw_identity_badge(frame, self.ed_name.text().strip(), self.ed_role.text().strip())
            frame = self._apply_branding_overlays(frame)

            self.current_frame = frame
            if self.vcam.active:
                self.vcam.send_bgr(frame)
            if self.recording and self.writer is not None:
                self.writer.write(frame)

            pm = bgr_to_pixmap(frame, self.preview.width(), self.preview.height())
            if not pm.isNull():
                self.preview.setPixmap(pm)
        except Exception as exc:
            logging.error("Tick error: %s", exc)
        finally:
            self._in_tick = False

    def closeEvent(self, event):
        try:
            self.timer.stop()
            self.vcam.stop()
            self._release_video()
            if self.cap is not None:
                self.cap.release()
            if self.writer is not None:
                self.writer.release()
        except Exception:
            pass
        super().closeEvent(event)


    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event):
        urls = event.mimeData().urls()
        if not urls:
            return
        path = urls[0].toLocalFile()
        if not path or not os.path.exists(path):
            return
        ext = Path(path).suffix.lower()
        if ext in {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}:
            self._apply_video_to_slot(self.active_slot, path)
            self.status.setText(f"Dropped Video -> LIVE CAM: {Path(path).name}")
        elif ext in {".png", ".jpg", ".jpeg", ".bmp", ".webp"}:
            self._apply_image_to_slot(self.active_slot, path)
            self.status.setText(f"Dropped Photo -> LIVE CAM: {Path(path).name}")

def main():
    install_exception_hook()
    app = QApplication(sys.argv)
    app.setStyleSheet(STUDIO_V6_QSS)
    win = ProCamStudioV6()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
