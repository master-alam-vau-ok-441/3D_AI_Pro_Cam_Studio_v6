import os
import cv2
import numpy as np

AI_MODELS = [
    "None",
    "Face Tracking Box",
    "Deepfake Face Swap",
    "Deepfake Morph Blend",
    "Deepfake Mask Overlay",
    "3D Stylize AI",
    "AI Detail Enhance",
    "AI Color Sketch",
    "3D Wireframe Glow",
]


class AIStudioEngine:
    """Thread-safe, fast AI, 3D & Deepfake Face-Swap overlay engine."""

    def __init__(self, cascade_path: str = ""):
        self.cascade = None
        self.source_face_img = None
        self.swap_strength = 0.85

        candidates = []
        if cascade_path:
            candidates.append(cascade_path)
        try:
            candidates.append(os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml"))
        except Exception:
            pass
        candidates.append(
            os.path.join(
                os.path.dirname(os.path.abspath(__file__)),
                "..",
                "cv2",
                "data",
                "haarcascade_frontalface_default.xml",
            )
        )

        for p in candidates:
            if p and os.path.exists(p):
                try:
                    clf = cv2.CascadeClassifier(p)
                    if clf is not None and not clf.empty():
                        self.cascade = clf
                        break
                except Exception:
                    pass

    def set_source_face(self, img: np.ndarray | None):
        if img is not None and getattr(img, "size", 0) > 0:
            self.source_face_img = img.copy()
        else:
            self.source_face_img = None

    def _detect_faces(self, frame: np.ndarray):
        if self.cascade is None or frame is None or frame.size == 0:
            return []
        try:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self.cascade.detectMultiScale(gray, 1.18, 5, minSize=(42, 42))
            return list(faces) if faces is not None else []
        except Exception:
            return []

    def _extract_face_patch(self, img: np.ndarray) -> np.ndarray | None:
        if img is None or img.size == 0:
            return None
        faces = self._detect_faces(img)
        if faces:
            x, y, w, h = max(faces, key=lambda r: r[2] * r[3])
            pad_x, pad_y = int(w * 0.12), int(h * 0.16)
            x1 = max(0, x - pad_x)
            y1 = max(0, y - pad_y)
            x2 = min(img.shape[1], x + w + pad_x)
            y2 = min(img.shape[0], y + h + pad_y)
            patch = img[y1:y2, x1:x2]
            if patch.size > 0:
                return patch
        h, w = img.shape[:2]
        side = min(h, w)
        cy, cx = h // 2, w // 2
        return img[max(0, cy - side // 2):min(h, cy + side // 2), max(0, cx - side // 2):min(w, cx + side // 2)]

    def _seamless_swap_face(self, target: np.ndarray, source_patch: np.ndarray, mode: str) -> np.ndarray:
        faces = self._detect_faces(target)
        if not faces:
            out = target.copy()
            cv2.putText(
                out,
                "DEEPFAKE AI: NO TARGET FACE",
                (18, 72),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                (56, 189, 248),
                2,
                cv2.LINE_AA,
            )
            return out

        out = target.copy()
        strength = float(np.clip(self.swap_strength, 0.1, 1.0))

        for (x, y, fw, fh) in faces:
            src_resized = cv2.resize(source_patch, (fw, fh), interpolation=cv2.INTER_LINEAR)

            # Elliptical feather mask for natural face blending
            mask = np.zeros((fh, fw), dtype=np.uint8)
            cv2.ellipse(mask, (fw // 2, fh // 2), (int(fw * 0.46), int(fh * 0.50)), 0, 0, 360, 255, -1)
            mask = cv2.GaussianBlur(mask, (max(5, (fw // 6) | 1), max(5, (fh // 6) | 1)), 0)

            roi = out[y:y + fh, x:x + fw].astype(np.float32)
            src_f = src_resized.astype(np.float32)

            if mode == "Deepfake Morph Blend":
                src_f = 0.55 * src_f + 0.45 * roi
            elif mode == "Deepfake Mask Overlay":
                grid = out[y:y + fh, x:x + fw].copy()
                cv2.ellipse(grid, (fw // 2, fh // 2), (int(fw * 0.46), int(fh * 0.50)), 0, 0, 360, (168, 85, 247), 2)
                for step in range(16, fh, 16):
                    cv2.line(grid, (0, step), (fw, step), (34, 211, 238), 1)
                for step in range(16, fw, 16):
                    cv2.line(grid, (step, 0), (step, fh), (34, 211, 238), 1)
                src_f = 0.6 * src_f + 0.4 * grid.astype(np.float32)

            # Try OpenCV seamlessClone first for realistic illumination transfer
            cloned = None
            try:
                center = (x + fw // 2, y + fh // 2)
                clone_src = np.clip(src_f, 0, 255).astype(np.uint8)
                cloned = cv2.seamlessClone(clone_src, out, mask, center, cv2.NORMAL_CLONE)
            except Exception:
                cloned = None

            if cloned is not None:
                blended_roi = cv2.addWeighted(cloned[y:y + fh, x:x + fw], strength, out[y:y + fh, x:x + fw], 1.0 - strength, 0)
                out[y:y + fh, x:x + fw] = blended_roi
            else:
                alpha = (mask.astype(np.float32) / 255.0)[:, :, None] * strength
                out[y:y + fh, x:x + fw] = np.clip(src_f * alpha + roi * (1.0 - alpha), 0, 255).astype(np.uint8)

            if mode == "Deepfake Mask Overlay":
                cv2.rectangle(out, (x, y), (x + fw, y + fh), (168, 85, 247), 2)
                cv2.putText(
                    out,
                    "DEEPFAKE SWAP ACTIVE",
                    (x, max(20, y - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (216, 180, 254),
                    2,
                    cv2.LINE_AA,
                )

        return out

    def process(self, frame: np.ndarray, mode: str) -> np.ndarray:
        if frame is None or frame.size == 0 or mode == "None":
            return frame
        try:
            if mode == "Face Tracking Box":
                faces = self._detect_faces(frame)
                if not faces:
                    return frame
                out = frame.copy()
                for (x, y, fw, fh) in faces:
                    cv2.rectangle(out, (x, y), (x + fw, y + fh), (34, 197, 94), 2)
                    cv2.putText(
                        out, "AI FACE LOCK", (x, max(20, y - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (34, 197, 94), 2, cv2.LINE_AA
                    )
                return out

            if mode in {"Deepfake Face Swap", "Deepfake Morph Blend", "Deepfake Mask Overlay"}:
                if self.source_face_img is None:
                    out = frame.copy()
                    cv2.putText(
                        out,
                        "LOAD SOURCE FACE IN AI 3D TAB",
                        (18, 72),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.62,
                        (250, 204, 21),
                        2,
                        cv2.LINE_AA,
                    )
                    return out
                patch = self._extract_face_patch(self.source_face_img)
                if patch is None:
                    return frame
                return self._seamless_swap_face(frame, patch, mode)

            if mode == "3D Stylize AI":
                small = cv2.resize(frame, (320, 240))
                st = cv2.stylization(small, sigma_s=55, sigma_r=0.45)
                return cv2.resize(st, (frame.shape[1], frame.shape[0]))
            if mode == "AI Detail Enhance":
                small = cv2.resize(frame, (320, 240))
                de = cv2.detailEnhance(small, sigma_s=15, sigma_r=0.2)
                return cv2.resize(de, (frame.shape[1], frame.shape[0]))
            if mode == "AI Color Sketch":
                small = cv2.resize(frame, (320, 240))
                _, cs = cv2.pencilSketch(small, sigma_s=50, sigma_r=0.07, shade_factor=0.05)
                return cv2.resize(cs, (frame.shape[1], frame.shape[0]))
            if mode == "3D Wireframe Glow":
                edges = cv2.Canny(frame, 70, 150)
                glow = np.zeros_like(frame)
                glow[:, :, 0] = edges
                glow[:, :, 1] = edges
                return cv2.addWeighted(frame, 0.5, glow, 0.85, 0)
        except Exception:
            return frame
        return frame
