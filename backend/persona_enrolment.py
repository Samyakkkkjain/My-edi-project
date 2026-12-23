"""Persona-style 5-angle guided face verification & consent enrolment engine (Pure Python/OpenCV, zero JS)."""

import base64
import threading
import time
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from face_pipeline import (
    _detect_faces,
    _extract_feature,
    _is_good_face_quality,
    estimate_face_pose,
    extract_best_face_embedding,
)
from live_camera import LIVE_CAMERA, _open_camera_capture
from surveillance_db import enroll_person_with_consent

PERSONA_POSES: List[Tuple[str, str, str]] = [
    ("center", "Center (Front)", "Look straight into the oval"),
    ("left", "Turn Left", "Slowly turn your head LEFT"),
    ("right", "Turn Right", "Slowly turn your head RIGHT"),
    ("up", "Look Up", "Tilt your chin slightly UP"),
    ("down", "Look Down", "Tilt your chin slightly DOWN"),
]

HOLD_FRAMES_REQUIRED = 4


def _encode_thumb_data_uri(frame_bgr: np.ndarray, bbox: Optional[Tuple[int, int, int, int]] = None) -> str:
    """Encode a compact JPEG thumbnail data URI for server-rendered angle preview cards."""
    h, w = frame_bgr.shape[:2]
    crop = frame_bgr
    if bbox is not None:
        fx, fy, fw, fh = bbox
        pad_x = int(fw * 0.25)
        pad_y = int(fh * 0.25)
        x0 = max(0, fx - pad_x)
        y0 = max(0, fy - pad_y)
        x1 = min(w, fx + fw + pad_x)
        y1 = min(h, fy + fh + pad_y)
        if x1 > x0 + 20 and y1 > y0 + 20:
            crop = frame_bgr[y0:y1, x0:x1]
    resized = cv2.resize(crop, (160, 160), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", resized, [cv2.IMWRITE_JPEG_QUALITY, 82])
    if not ok:
        return ""
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _placeholder_persona_frame(msg: str) -> bytes:
    img = np.full((420, 640, 3), 24, dtype=np.uint8)
    cv2.putText(img, msg[:54], (34, 210), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (226, 232, 240), 2, cv2.LINE_AA)
    ok, buf = cv2.imencode(".jpg", img)
    return buf.tobytes() if ok else b""


class PersonaEnrolmentManager:
    """Streams an OpenCV Persona oval-guided capture UI and collects 5 multi-angle embeddings."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._running = False
        self._error = ""
        self._person_id = ""
        self._full_name = ""
        self._role = "Volunteer"
        self._camera_source = "0"
        self._latest_jpeg: bytes = _placeholder_persona_frame("Persona camera idle")
        self._last_raw_frame: Optional[np.ndarray] = None
        self._last_display_frame: Optional[np.ndarray] = None
        self._captured_vectors: Dict[str, np.ndarray] = {}
        self._captured_meta: Dict[str, Dict[str, Any]] = {}
        self._hold_pose = ""
        self._hold_count = 0
        self._just_captured_banner = ""
        self._just_captured_until = 0.0

    def is_running(self) -> bool:
        with self._lock:
            return self._running

    def _current_target_pose(self) -> Optional[Tuple[str, str, str]]:
        for key, title, hint in PERSONA_POSES:
            if key not in self._captured_vectors:
                return (key, title, hint)
        return None

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            steps = []
            target = self._current_target_pose()
            target_key = target[0] if target else None
            for idx, (key, title, hint) in enumerate(PERSONA_POSES, start=1):
                captured = key in self._captured_vectors
                steps.append(
                    {
                        "index": idx,
                        "key": key,
                        "title": title,
                        "hint": hint,
                        "captured": captured,
                        "active": (key == target_key),
                        "meta": self._captured_meta.get(key, {}),
                    }
                )
            return {
                "running": self._running,
                "error": self._error,
                "person_id": self._person_id,
                "full_name": self._full_name,
                "role": self._role,
                "camera_source": self._camera_source,
                "captured_count": len(self._captured_vectors),
                "total_steps": len(PERSONA_POSES),
                "all_complete": len(self._captured_vectors) == len(PERSONA_POSES),
                "current_step": target[1] if target else "All 5 Angles Verified",
                "current_hint": target[2] if target else "Click 'Save Verified 5-Angle Persona Enrolment' below.",
                "steps": steps,
            }

    def start_session(
        self,
        person_id: str,
        full_name: str,
        role: str,
        camera_source: str,
    ) -> Tuple[bool, str]:
        if LIVE_CAMERA.is_running():
            LIVE_CAMERA.stop_live()

        self.stop_session()
        cap, resolved_src, err = _open_camera_capture(camera_source)
        if cap is None:
            with self._lock:
                self._error = err
            return False, err

        with self._lock:
            self._stop_event.clear()
            self._running = True
            self._error = ""
            self._person_id = person_id
            self._full_name = full_name
            self._role = role
            self._camera_source = resolved_src
            self._captured_vectors = {}
            self._captured_meta = {}
            self._hold_pose = ""
            self._hold_count = 0
            self._last_raw_frame = None
            self._last_display_frame = None
            self._just_captured_banner = ""
            self._just_captured_until = 0.0
            self._latest_jpeg = _placeholder_persona_frame("Starting Persona 5-Angle Camera...")

        self._thread = threading.Thread(target=self._run_loop, args=(cap,), daemon=True)
        self._thread.start()
        return True, f"Persona live verification started for {full_name} ({person_id})."

    def stop_session(self) -> None:
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        with self._lock:
            self._running = False
            self._thread = None

    def capture_current_step(self) -> Tuple[bool, str]:
        """Manual fallback capture for the currently pending Persona angle."""
        with self._lock:
            if not self._running or self._last_raw_frame is None:
                return False, "No live Persona camera frame available yet."
            target = self._current_target_pose()
            if target is None:
                return True, "All 5 Persona angles are already captured."
            pose_key, pose_title, _ = target
            raw = self._last_raw_frame.copy()
            disp = self._last_display_frame.copy() if self._last_display_frame is not None else cv2.flip(raw, 1)

        vec = extract_best_face_embedding(raw)
        if vec is None:
            return False, "No clear face visible in frame. Center your face inside the oval and try again."

        faces = _detect_faces(disp)
        bbox = None
        if len(faces) > 0:
            bf = max(faces, key=lambda f: float(f[2] * f[3] * f[-1]))
            bbox = (int(bf[0]), int(bf[1]), int(bf[2]), int(bf[3]))

        thumb = _encode_thumb_data_uri(disp, bbox)
        with self._lock:
            self._captured_vectors[pose_key] = vec
            self._captured_meta[pose_key] = {
                "captured_at": datetime.now().strftime("%H:%M:%S"),
                "mode": "manual",
                "thumb": thumb,
            }
            self._hold_pose = ""
            self._hold_count = 0
            self._just_captured_banner = f"CAPTURED: {pose_title.upper()}"
            self._just_captured_until = time.time() + 1.4
        return True, f"Captured {pose_title}."

    def complete_and_save(self, connection, actor: str = "admin", allow_partial: bool = False) -> Tuple[bool, str, int]:
        """Save verified multi-angle SFace embeddings with consent to SQLite."""
        with self._lock:
            person_id = self._person_id
            full_name = self._full_name
            role = self._role
            vectors = dict(self._captured_vectors)

        if not person_id or not full_name:
            return False, "Persona session expired. Start verification again.", 0

        if not allow_partial and len(vectors) < len(PERSONA_POSES):
            missing = [title for key, title, _ in PERSONA_POSES if key not in vectors]
            return (
                False,
                f"Persona verification incomplete ({len(vectors)}/5). Missing angle(s): {', '.join(missing)}.",
                len(vectors),
            )

        if not vectors:
            return False, "No face angles captured yet.", 0

        embeddings = [(f"persona_{key}", vectors[key]) for key, _, _ in PERSONA_POSES if key in vectors]
        enroll_person_with_consent(
            connection,
            person_id=person_id,
            full_name=full_name,
            role=role,
            embeddings=embeddings,
            actor=actor,
            replace_existing=True,
        )
        self.stop_session()
        return True, f"Persona 5-angle verification complete for {full_name} ({person_id}). Saved {len(embeddings)} encrypted SFace embeddings.", len(embeddings)

    def _draw_persona_hud(
        self,
        display: np.ndarray,
        pose_info: Optional[Dict[str, Any]],
        target: Optional[Tuple[str, str, str]],
        captured_keys: set,
        hold_count: int,
        banner: str,
    ) -> np.ndarray:
        h, w = display.shape[:2]
        cx, cy = w // 2, int(h * 0.48)
        rx, ry = max(90, int(w * 0.19)), max(120, int(h * 0.32))

        # Dim outside the Persona oval guide
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.ellipse(mask, (cx, cy), (rx, ry), 0, 0, 360, 255, -1)
        dimmed = (display * 0.42).astype(np.uint8)
        out = np.where(mask[:, :, None] == 255, display, dimmed)

        # Base Persona ring
        ring_color = (22, 163, 74) if target is None else (219, 234, 254)
        cv2.ellipse(out, (cx, cy), (rx, ry), 0, 0, 360, ring_color, 3, cv2.LINE_AA)

        # Directional arc segments around oval (Up, Right, Down, Left)
        arc_specs = [
            ("up", 230, 310),
            ("right", 320, 400),
            ("down", 50, 130),
            ("left", 140, 220),
        ]
        target_key = target[0] if target else ""
        for akey, a_start, a_end in arc_specs:
            if akey in captured_keys:
                acol = (34, 197, 94)  # Teal/Green completed
                thick = 7
            elif akey == target_key:
                acol = (37, 99, 235)  # Cobalt active target
                thick = 8
            else:
                acol = (148, 163, 184)
                thick = 3
            cv2.ellipse(out, (cx, cy), (rx + 10, ry + 10), 0, a_start, a_end, acol, thick, cv2.LINE_AA)

        # Center dot indicator
        if "center" in captured_keys:
            cv2.ellipse(out, (cx, cy), (rx - 6, ry - 6), 0, 0, 360, (34, 197, 94), 2, cv2.LINE_AA)

        # Directional arrow hint on active angle
        if target_key == "left":
            cv2.arrowedLine(out, (cx - rx - 16, cy), (cx - rx - 58, cy), (59, 130, 246), 4, tipLength=0.45)
        elif target_key == "right":
            cv2.arrowedLine(out, (cx + rx + 16, cy), (cx + rx + 58, cy), (59, 130, 246), 4, tipLength=0.45)
        elif target_key == "up":
            cv2.arrowedLine(out, (cx, cy - ry - 12), (cx, cy - ry - 48), (59, 130, 246), 4, tipLength=0.45)
        elif target_key == "down":
            cv2.arrowedLine(out, (cx, cy + ry + 12), (cx, cy + ry + 48), (59, 130, 246), 4, tipLength=0.45)

        # Top Persona Header Bar
        cv2.rectangle(out, (0, 0), (w, 64), (15, 23, 42), -1)
        if target is None:
            top_txt = "PERSONA VERIFIED: ALL 5 ANGLES CAPTURED!"
            sub_txt = "Click 'Save Verified 5-Angle Persona Enrolment' below."
            head_col = (74, 222, 128)
        else:
            step_num = len(captured_keys) + 1
            top_txt = f"PERSONA STEP {step_num}/5: {target[1].upper()}"
            if banner:
                sub_txt = banner
                head_col = (74, 222, 128)
            elif pose_info is None:
                sub_txt = "Position your face inside the oval guide"
                head_col = (248, 250, 252)
            elif pose_info["pose"] == "position":
                sub_txt = "Center face inside oval and move slightly closer"
                head_col = (251, 191, 36)
            elif pose_info["pose"] == target_key:
                sub_txt = f"Hold steady... ({hold_count}/{HOLD_FRAMES_REQUIRED})"
                head_col = (74, 222, 128)
            else:
                sub_txt = target[2]
                head_col = (191, 219, 254)

        cv2.putText(out, top_txt, (16, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.66, head_col, 2, cv2.LINE_AA)
        cv2.putText(out, sub_txt, (16, 51), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (226, 232, 240), 1, cv2.LINE_AA)

        # Bottom checklist strip
        cv2.rectangle(out, (0, h - 42), (w, h), (15, 23, 42), -1)
        x_cursor = 14
        for key, title, _ in PERSONA_POSES:
            short = key.upper()
            done = key in captured_keys
            col = (74, 222, 128) if done else ((96, 165, 250) if key == target_key else (148, 163, 184))
            mark = "[OK]" if done else "[  ]"
            label = f"{mark} {short}"
            cv2.putText(out, label, (x_cursor, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.48, col, 2 if done else 1, cv2.LINE_AA)
            x_cursor += int(w / 5.1)

        return out

    def _run_loop(self, cap: cv2.VideoCapture) -> None:
        failures = 0
        try:
            while not self._stop_event.is_set():
                ret, raw_frame = cap.read()
                if not ret or raw_frame is None:
                    failures += 1
                    if failures > 40:
                        with self._lock:
                            self._error = "Persona camera feed disconnected."
                        break
                    time.sleep(0.05)
                    continue
                failures = 0

                # Resize oversized IP webcam frames for smooth real-time HUD FPS
                fh, fw = raw_frame.shape[:2]
                if fw > 800:
                    scale = 800.0 / fw
                    raw_frame = cv2.resize(raw_frame, (800, int(fh * scale)))

                display = cv2.flip(raw_frame, 1)
                faces_disp = _detect_faces(display)
                pose_info: Optional[Dict[str, Any]] = None
                best_disp_face = None
                if len(faces_disp) > 0:
                    best_disp_face = max(faces_disp, key=lambda f: float(f[2] * f[3] * f[-1]))
                    if _is_good_face_quality(display, best_disp_face, min_size=26):
                        pose_info = estimate_face_pose(display, best_disp_face)

                with self._lock:
                    self._last_raw_frame = raw_frame
                    self._last_display_frame = display
                    target = self._current_target_pose()
                    banner = self._just_captured_banner if time.time() < self._just_captured_until else ""
                    if time.time() >= self._just_captured_until:
                        self._just_captured_banner = ""

                if target is not None and pose_info is not None and pose_info["pose"] == target[0]:
                    with self._lock:
                        if self._hold_pose == target[0]:
                            self._hold_count += 1
                        else:
                            self._hold_pose = target[0]
                            self._hold_count = 1
                        hold_now = self._hold_count

                    if hold_now >= HOLD_FRAMES_REQUIRED:
                        # Extract clean SFace embedding from raw unflipped frame for accurate gate recognition
                        raw_faces = _detect_faces(raw_frame)
                        vec = None
                        if len(raw_faces) > 0:
                            best_raw = max(raw_faces, key=lambda f: float(f[2] * f[3] * f[-1]))
                            if _is_good_face_quality(raw_frame, best_raw, min_size=24):
                                vec = _extract_feature(raw_frame, best_raw)
                        if vec is not None:
                            thumb = _encode_thumb_data_uri(display, pose_info["bbox"])
                            with self._lock:
                                if target[0] not in self._captured_vectors:
                                    self._captured_vectors[target[0]] = vec
                                    self._captured_meta[target[0]] = {
                                        "captured_at": datetime.now().strftime("%H:%M:%S"),
                                        "yaw": pose_info["yaw"],
                                        "pitch": pose_info["pitch"],
                                        "score": pose_info["score"],
                                        "mode": "auto",
                                        "thumb": thumb,
                                    }
                                    self._just_captured_banner = f"CAPTURED: {target[1].upper()}!"
                                    self._just_captured_until = time.time() + 1.4
                                self._hold_pose = ""
                                self._hold_count = 0
                else:
                    with self._lock:
                        self._hold_pose = ""
                        self._hold_count = 0

                with self._lock:
                    target_after = self._current_target_pose()
                    captured_keys = set(self._captured_vectors.keys())
                    hold_count_now = self._hold_count
                    banner_now = self._just_captured_banner if time.time() < self._just_captured_until else ""

                hud = self._draw_persona_hud(
                    display, pose_info, target_after, captured_keys, hold_count_now, banner_now
                )
                ok, buf = cv2.imencode(".jpg", hud, [cv2.IMWRITE_JPEG_QUALITY, 82])
                if ok:
                    with self._lock:
                        self._latest_jpeg = buf.tobytes()

                time.sleep(0.03)
        finally:
            cap.release()
            with self._lock:
                self._running = False

    def mjpeg_generator(self):
        while True:
            with self._lock:
                frame = self._latest_jpeg
                running = self._running
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"
            )
            if not running:
                break
            time.sleep(0.06)


PERSONA_SESSION = PersonaEnrolmentManager()
