import logging
import cv2

logger = logging.getLogger("3D_AI_Pro_Cam")

try:
    import pyvirtualcam
    HAS_PYVIRTUALCAM = True
except Exception:
    pyvirtualcam = None
    HAS_PYVIRTUALCAM = False


class SafeVirtualCamera:
    """Crash-safe Virtual Camera wrapper supporting Auto, ManyCam (DirectShow), and OBS."""

    def __init__(self, width: int = 640, height: int = 480, fps: int = 24):
        self.width = width
        self.height = height
        self.fps = fps
        self.cam = None
        self.active = False
        self.backend_name = "None"
        self.selected_mode = "ManyCam (Auto Fallback)"
        self.last_error = ""

    def start(self, preferred: str = "auto") -> tuple[bool, str]:
        if self.active:
            return True, f"Already active ({self.backend_name})"
        if not HAS_PYVIRTUALCAM:
            self.last_error = "pyvirtualcam মডিউল পাওয়া যায়নি।"
            return False, self.last_error

        pref = (preferred or "auto").lower()
        if "manycam" in pref:
            backend_order = [None, "unitycapture", "obs"]
        elif "obs" in pref:
            backend_order = ["obs", None]
        else:
            backend_order = [None, "obs", "unitycapture"]

        attempts = []
        for backend in backend_order:
            for (w, h, fps) in [
                (self.width, self.height, self.fps),
                (1280, 720, 30),
                (640, 480, 30),
            ]:
                attempts.append((backend, w, h, fps))

        for backend, w, h, fps in attempts:
            try:
                kw = dict(width=w, height=h, fps=fps)
                if backend:
                    kw["backend"] = backend
                self.cam = pyvirtualcam.Camera(**kw)
                self.width = w
                self.height = h
                self.active = True
                dev = getattr(self.cam, "device", "Virtual Camera")
                self.backend_name = f"{dev}"
                self.last_error = ""
                return True, f"Connected: {self.backend_name} ({w}x{h}@{fps})"
            except Exception as exc:
                self.last_error = str(exc)
                logger.warning("VirtualCam backend=%s %sx%s@%s failed: %s", backend, w, h, fps, exc)
                self.cam = None

        self.active = False
        return (
            False,
            "কোনো ভার্চুয়াল ক্যামেরা (ManyCam / OBS) পাওয়া যায়নি। "
            "পিসিতে ManyCam বা 64-bit OBS Studio চালু করে আবার চেষ্টা করুন।",
        )

    def send_bgr(self, frame_bgr) -> bool:
        if not self.active or self.cam is None or frame_bgr is None:
            return False
        try:
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            if rgb.shape[1] != self.width or rgb.shape[0] != self.height:
                rgb = cv2.resize(rgb, (self.width, self.height))
            self.cam.send(rgb)
            return True
        except Exception as exc:
            logger.error("VirtualCam send failed: %s", exc)
            self.stop()
            return False

    def stop(self):
        self.active = False
        if self.cam is not None:
            try:
                self.cam.close()
            except Exception:
                pass
            self.cam = None
        self.backend_name = "None"
