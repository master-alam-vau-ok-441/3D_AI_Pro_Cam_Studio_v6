import cv2
import numpy as np

MANYCAMEFFECTS = [
    "MC Blur",
    "MC Pixelate",
    "MC Cartoon",
    "MC Mirror",
    "MC Kaleidoscope",
    "MC Glow",
    "MC Vintage",
    "MC Fisheye",
]

OBS_EFFECTS = [
    "OBS Sharpen",
    "OBS Color Grade",
    "OBS LUT Warm",
    "OBS LUT Cool",
    "OBS Chroma Clean",
    "OBS Vignette",
    "OBS Scanlines",
    "OBS Denoise",
]

EFFECT_LIST = [
    "Normal",
    "Mirror",
    "Sharpen",
    "HDR Enhance",
    "Cartoon",
    "Grayscale",
    "Sepia",
    "Edge Glow",
] + MANYCAMEFFECTS + OBS_EFFECTS


def animate_image_to_frame(img: np.ndarray, mode: str, phase: float, out_w: int, out_h: int) -> np.ndarray:
    if img is None or img.size == 0:
        return np.zeros((out_h, out_w, 3), dtype=np.uint8)
    h, w = img.shape[:2]
    scale = max(out_w / max(1, w), out_h / max(1, h))
    dx = 0.0
    dy = 0.0
    angle = 0.0
    zoom = 1.0

    if mode == "Orbit 3D":
        dx = np.sin(phase) * w * 0.04
        angle = np.sin(phase) * 4.0
        zoom = 1.04
    elif mode == "Pan Right":
        dx = -((phase * 18) % max(1, w * 0.12))
        zoom = 1.12
    elif mode == "Pan Left":
        dx = (phase * 18) % max(1, w * 0.12)
        zoom = 1.12
    elif mode == "Pan Up":
        dy = (phase * 14) % max(1, h * 0.12)
        zoom = 1.12
    elif mode == "Pan Down":
        dy = -((phase * 14) % max(1, h * 0.12))
        zoom = 1.12
    elif mode == "Zoom Pulse":
        zoom = 1.06 + 0.06 * np.sin(phase * 1.4)
    elif mode == "Tilt Sway":
        angle = np.sin(phase * 1.2) * 5.0
        zoom = 1.08
    elif mode == "Rotate Left":
        angle = -((phase * 12) % 360)
        zoom = 1.05
    elif mode == "Rotate Right":
        angle = (phase * 12) % 360
        zoom = 1.05

    cx, cy = w / 2.0, h / 2.0
    M = cv2.getRotationMatrix2D((cx, cy), angle, scale * zoom)
    M[0, 2] += (out_w / 2.0 - cx) + dx
    M[1, 2] += (out_h / 2.0 - cy) + dy
    return cv2.warpAffine(img, M, (out_w, out_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)


def apply_background(frame: np.ndarray, bg_img: np.ndarray | None, mode: str, alpha: float) -> np.ndarray:
    if frame is None or frame.size == 0:
        return frame
    h, w = frame.shape[:2]
    if mode == "Blur Background":
        k = max(5, int(alpha * 45) | 1)
        blurred = cv2.GaussianBlur(frame, (k, k), 0)
        return cv2.addWeighted(frame, 1.0 - min(0.85, alpha), blurred, min(0.85, alpha), 0)
    if mode == "Solid Color":
        solid = np.full((h, w, 3), (24, 64, 48), dtype=np.uint8)
        return cv2.addWeighted(frame, 0.55, solid, 0.45, 0)
    if mode == "Image Blend" and bg_img is not None and bg_img.size > 0:
        bg = cv2.resize(bg_img, (w, h), interpolation=cv2.INTER_LINEAR)
        a = float(np.clip(alpha, 0.1, 0.9))
        return cv2.addWeighted(frame, 1.0 - a * 0.6, bg, a * 0.6, 0)
    if mode == "Chroma Green Screen":
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, (35, 45, 45), (85, 255, 255))
        bg = cv2.resize(bg_img, (w, h)) if (bg_img is not None and bg_img.size > 0) else np.full((h, w, 3), (20, 180, 20), dtype=np.uint8)
        out = frame.copy()
        out[mask > 0] = bg[mask > 0]
        return out
    return frame


def apply_effect(frame: np.ndarray, mode: str) -> np.ndarray:
    if frame is None or frame.size == 0 or mode == "Normal":
        return frame
    h, w = frame.shape[:2]
    if mode == "Mirror":
        return cv2.flip(frame, 1)
    if mode in {"Sharpen", "OBS Sharpen"}:
        kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)
        return cv2.filter2D(frame, -1, kernel)
    if mode == "HDR Enhance":
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8)).apply(l)
        return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)
    if mode in {"Cartoon", "MC Cartoon"}:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        edges = cv2.adaptiveThreshold(cv2.medianBlur(gray, 5), 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 9, 9)
        color = cv2.bilateralFilter(frame, 7, 120, 120)
        return cv2.bitwise_and(color, cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR))
    if mode == "Grayscale":
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
    if mode == "Sepia":
        kernel = np.array([[0.272, 0.534, 0.131], [0.349, 0.686, 0.168], [0.393, 0.769, 0.189]], dtype=np.float32)
        return np.clip(cv2.transform(frame, kernel), 0, 255).astype(np.uint8)
    if mode == "Edge Glow":
        edges = cv2.Canny(frame, 70, 160)
        glow = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
        return cv2.addWeighted(frame, 0.85, glow, 0.65, 0)
    if mode == "MC Blur":
        return cv2.GaussianBlur(frame, (21, 21), 0)
    if mode == "MC Pixelate":
        small = cv2.resize(frame, (max(16, w // 16), max(12, h // 16)), interpolation=cv2.INTER_LINEAR)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
    if mode == "MC Mirror":
        left = frame[:, : w // 2]
        return np.hstack([left, cv2.flip(left, 1)])
    if mode == "MC Kaleidoscope":
        q = frame[: h // 2, : w // 2]
        top = np.hstack([q, cv2.flip(q, 1)])
        return np.vstack([top, cv2.flip(top, 0)])
    if mode == "MC Glow":
        blur = cv2.GaussianBlur(frame, (31, 31), 0)
        return cv2.addWeighted(frame, 0.72, blur, 0.55, 0)
    if mode == "MC Vintage":
        out = frame.astype(np.float32)
        out[:, :, 2] = np.clip(out[:, :, 2] * 1.12 + 8, 0, 255)
        out[:, :, 0] = np.clip(out[:, :, 0] * 0.88, 0, 255)
        return out.astype(np.uint8)
    if mode == "MC Fisheye":
        grid_x, grid_y = np.meshgrid(np.linspace(-1, 1, w), np.linspace(-1, 1, h))
        r = np.sqrt(grid_x ** 2 + grid_y ** 2)
        k = 0.25
        map_x = ((grid_x * (1 + k * r ** 2) + 1) * 0.5 * (w - 1)).astype(np.float32)
        map_y = ((grid_y * (1 + k * r ** 2) + 1) * 0.5 * (h - 1)).astype(np.float32)
        return cv2.remap(frame, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    if mode == "OBS Color Grade":
        out = cv2.convertScaleAbs(frame, alpha=1.12, beta=6)
        return out
    if mode == "OBS LUT Warm":
        out = frame.astype(np.float32)
        out[:, :, 2] = np.clip(out[:, :, 2] * 1.15, 0, 255)
        out[:, :, 1] = np.clip(out[:, :, 1] * 1.04, 0, 255)
        return out.astype(np.uint8)
    if mode == "OBS LUT Cool":
        out = frame.astype(np.float32)
        out[:, :, 0] = np.clip(out[:, :, 0] * 1.16, 0, 255)
        out[:, :, 2] = np.clip(out[:, :, 2] * 0.94, 0, 255)
        return out.astype(np.uint8)
    if mode == "OBS Chroma Clean":
        return cv2.bilateralFilter(frame, 5, 60, 60)
    if mode == "OBS Vignette":
        y, x = np.ogrid[:h, :w]
        cy, cx = h / 2.0, w / 2.0
        dist = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
        mask = np.clip(1.0 - (dist / (max(cx, cy) * 1.25)) ** 2, 0.25, 1.0).astype(np.float32)
        return (frame.astype(np.float32) * mask[:, :, None]).astype(np.uint8)
    if mode == "OBS Scanlines":
        out = frame.copy()
        out[::3, :, :] = (out[::3, :, :].astype(np.float32) * 0.65).astype(np.uint8)
        return out
    if mode == "OBS Denoise":
        return cv2.fastNlMeansDenoisingColored(frame, None, 4, 4, 7, 15)
    return frame


def draw_text_overlay(frame: np.ndarray, text: str) -> np.ndarray:
    out = frame.copy()
    cv2.rectangle(out, (16, 14), (min(out.shape[1] - 16, 16 + len(text) * 13 + 24), 52), (15, 23, 42), -1)
    cv2.putText(out, text, (26, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def draw_identity_badge(frame: np.ndarray, name: str, role: str) -> np.ndarray:
    out = frame.copy()
    h, w = out.shape[:2]
    cv2.rectangle(out, (18, h - 78), (min(w - 18, 360), h - 18), (15, 23, 42), -1)
    cv2.rectangle(out, (18, h - 78), (26, h - 18), (37, 99, 235), -1)
    cv2.putText(out, name or "LIVE USER", (38, h - 48), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (255, 255, 255), 2, cv2.LINE_AA)
    if role:
        cv2.putText(out, role, (38, h - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (148, 163, 184), 1, cv2.LINE_AA)
    return out
