import time
import cv2
import numpy as np


class LivenessVerifier:
    """Auto Liveness Verify + Bright Smile + Continuous Running Video for IMG To VID."""

    STEPS = [
        ("Straight Still", "VERIFY: LOOK STRAIGHT", 1.5),
        ("Look Right", "VERIFY: TURN RIGHT", 1.8),
        ("Return Center", "VERIFY: CENTER", 1.2),
        ("Turn Left", "VERIFY: TURN LEFT", 1.8),
        ("Tilt Up", "VERIFY: TILT UP", 1.6),
        ("Look Down", "VERIFY: LOOK DOWN", 1.6),
        ("Verified Smile", "VERIFIED - LIVE RUNNING", 2.2),
    ]

    DEFAULT_PROMPT = (
        "static handheld selfie camera, the subject keeps their body still with a bright natural smile "
        "and slowly turns their head to the right, returns to center, turns their head to the left, "
        "tilts their head up and then looks down, natural physical exposure, consistent lighting, "
        "smooth realistic motion"
    )

    def __init__(self):
        self.active = False
        self.loop = True
        self.idx = 0
        self.start_t = 0.0
        self.prompt = self.DEFAULT_PROMPT
        self.smile_intensity = 0.80
        self.motion_strength = 1.05
        self.verified = False

    def start(self, loop: bool = True, prompt: str | None = None):
        self.active = True
        self.loop = loop
        self.idx = 0
        self.verified = False
        self.start_t = time.monotonic()
        if prompt is not None and prompt.strip():
            self.prompt = prompt.strip()

    def stop(self):
        self.active = False

    def _apply_bright_smile(self, frame: np.ndarray, strength: float) -> np.ndarray:
        if strength <= 0.01 or frame is None or frame.size == 0:
            return frame
        h, w = frame.shape[:2]
        out = frame.copy().astype(np.float32)

        # Gentle overall face-area brightness & warm glow
        face_mask = np.zeros((h, w), dtype=np.float32)
        cv2.ellipse(face_mask, (w // 2, int(h * 0.48)), (int(w * 0.24), int(h * 0.32)), 0, 0, 360, 1.0, -1)
        face_mask = cv2.GaussianBlur(face_mask, (0, 0), sigmaX=max(12, w * 0.07), sigmaY=max(12, h * 0.07))
        bright_gain = 1.0 + (0.10 * strength)
        out = out * (1.0 - face_mask[:, :, None] * 0.25 + face_mask[:, :, None] * 0.25 * bright_gain)

        # Lower-cheek lift & subtle smile curve
        y1, y2 = int(h * 0.55), int(h * 0.80)
        x1, x2 = int(w * 0.28), int(w * 0.72)
        if y2 > y1 and x2 > x1:
            roi = out[y1:y2, x1:x2]
            rh, rw = roi.shape[:2]
            lift = max(2, int(rh * 0.075 * strength))
            M = np.float32([[1.0, 0.0, 0.0], [0.0, 1.0, -lift]])
            shifted = cv2.warpAffine(roi, M, (rw, rh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
            mask = np.zeros((rh, rw), dtype=np.float32)
            cv2.ellipse(mask, (rw // 2, rh // 2), (int(rw * 0.44), int(rh * 0.40)), 0, 0, 360, 1.0, -1)
            mask = cv2.GaussianBlur(mask, (max(5, (rw // 4) | 1), max(5, (rh // 4) | 1)), 0)
            alpha = mask[:, :, None] * min(0.42, 0.28 * strength)
            roi = shifted * alpha + roi * (1.0 - alpha)
            # Subtle warm highlight on smile
            roi[:, :, 2] = np.clip(roi[:, :, 2] + 8.0 * strength * mask, 0, 255)
            roi[:, :, 1] = np.clip(roi[:, :, 1] + 5.0 * strength * mask, 0, 255)
            out[y1:y2, x1:x2] = roi

        return np.clip(out, 0, 255).astype(np.uint8)

    def render_frame(
        self,
        img: np.ndarray,
        out_w: int = 640,
        out_h: int = 480,
        show_hud: bool = True,
        smile_enabled: bool = True,
    ) -> np.ndarray:
        if img is None or img.size == 0:
            return np.zeros((out_h, out_w, 3), dtype=np.uint8)

        name, label, dur = self.STEPS[self.idx]
        elapsed = time.monotonic() - self.start_t
        p = min(1.0, elapsed / max(0.1, dur))

        if elapsed >= dur:
            if self.idx + 1 < len(self.STEPS):
                self.idx += 1
                self.start_t = time.monotonic()
                if self.idx == len(self.STEPS) - 1:
                    self.verified = True
            elif self.loop:
                # Keep running continuously as a live video with gentle breathing & smile
                self.idx = len(self.STEPS) - 1
                self.verified = True
                self.start_t = time.monotonic()
            else:
                self.active = False
                self.verified = True
                label = "VERIFIED"

        ease = 0.5 - 0.5 * np.cos(np.pi * p)
        s_factor = float(np.clip(self.motion_strength, 0.2, 2.0))

        h, w = img.shape[:2]
        scale = max(out_w / max(1, w), out_h / max(1, h)) * 1.18

        dx = 0.0
        dy = 0.0
        angle = 0.0
        zoom_mul = 1.0 + 0.015 * np.sin(np.pi * p)

        if name == "Look Right":
            dx = -w * 0.06 * ease * s_factor
            angle = -4.8 * ease * s_factor
        elif name == "Return Center":
            dx = -w * 0.06 * (1.0 - ease) * s_factor
            angle = -4.8 * (1.0 - ease) * s_factor
        elif name == "Turn Left":
            dx = w * 0.06 * ease * s_factor
            angle = 4.8 * ease * s_factor
        elif name == "Tilt Up":
            dx = w * 0.06 * (1.0 - ease) * s_factor
            dy = h * 0.048 * ease * s_factor
            angle = 4.8 * (1.0 - ease) * s_factor
        elif name == "Look Down":
            dy = h * 0.048 * (1.0 - ease) * s_factor - h * 0.048 * ease * s_factor
            angle = -2.2 * ease * s_factor
        elif name == "Verified Smile":
            # Continuous smooth living video motion after verification
            t = time.monotonic()
            dx = w * 0.018 * np.sin(t * 1.1) * s_factor
            dy = h * 0.012 * np.cos(t * 0.9) * s_factor
            angle = 1.4 * np.sin(t * 1.1) * s_factor
            zoom_mul = 1.0 + 0.018 * np.sin(t * 0.8)

        center = (w / 2.0, h / 2.0)
        M = cv2.getRotationMatrix2D(center, angle, scale * zoom_mul)
        M[0, 2] += (out_w / 2.0 - center[0]) + dx
        M[1, 2] += (out_h / 2.0 - center[1]) + dy
        frame = cv2.warpAffine(
            img,
            M,
            (out_w, out_h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )

        # Natural handheld selfie micro-breathing
        jitter_x = 1.5 * np.sin(time.monotonic() * 2.1)
        jitter_y = 1.1 * np.cos(time.monotonic() * 1.7)
        M_cam = np.float32([[1.0, 0.0, jitter_x], [0.0, 1.0, jitter_y]])
        frame = cv2.warpAffine(frame, M_cam, (out_w, out_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

        if smile_enabled:
            frame = self._apply_bright_smile(frame, self.smile_intensity)

        if show_hud:
            cv2.rectangle(frame, (14, 14), (out_w - 14, 54), (15, 23, 42), -1)
            cv2.rectangle(frame, (14, 14), (out_w - 14, 54), (34, 197, 94), 2)
            cv2.putText(
                frame,
                f"IMG TO VID: {label}",
                (24, 41),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (134, 239, 172),
                2,
                cv2.LINE_AA,
            )
        return frame
