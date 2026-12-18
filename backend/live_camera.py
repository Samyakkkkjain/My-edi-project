"""Live hardware camera manager (USB webcam / Phone IP / RTSP) for Crowd Monitoring & Phase 1 Surveillance."""

import math
import socket
import threading
import time
from collections import defaultdict
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse, urlunparse

import cv2
import numpy as np

from face_pipeline import (
    is_duplicate_face,
    process_surveillance_frame,
    save_alert_snapshot,
    save_fest_snapshot,
)
from surveillance_db import (
    create_fest_entry_log,
    create_surveillance_alert,
    load_active_enrolled_embeddings,
    load_fest_registered_embeddings,
    record_rule_based_attendance,
)
from yolo_processor import (
    _classify_density,
    _describe_hotspots,
    _enhance_low_light,
    _generate_recommendations,
    _match_tracks,
    _save_heatmap,
    detect_persons_yolo,
    get_yolo_model,
)


def parse_camera_source(raw_source: str):
    """Convert '0'/'1' to int webcam index or normalize IP Webcam stream URL."""
    s = (raw_source or "").strip()
    if s.isdigit():
        return int(s)
    if s.startswith(("http://", "https://")):
        parsed = urlparse(s)
        if not parsed.path or parsed.path == "/":
            parsed = parsed._replace(path="/video")
            s = urlunparse(parsed)
    return s


def _open_camera_capture(raw_source: str) -> Tuple[Optional[cv2.VideoCapture], str, str]:
    """Open webcam or IP camera with fast TCP check so unreachable URLs fail cleanly."""
    src = parse_camera_source(raw_source)
    if isinstance(src, str) and src.startswith(("http://", "https://", "rtsp://")):
        parsed = urlparse(src)
        host = parsed.hostname
        port = parsed.port or (443 if parsed.scheme == "https" else 554 if parsed.scheme == "rtsp" else 80)
        if host:
            try:
                with socket.create_connection((host, port), timeout=3.0):
                    pass
            except OSError:
                return (
                    None,
                    src,
                    (
                        f"Cannot reach {host}:{port}. Keep the IP Webcam app open with 'Start server' active, "
                        "and ensure both devices share Wi-Fi/Hotspot (or use USB Tethering if hotspot blocks port 8080)."
                    ),
                )

    if isinstance(src, int):
        cap = cv2.VideoCapture(src, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(src)
    else:
        cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        cap.release()
        return None, str(src), f"Could not open camera source '{src}'. Check webcam index or IP Webcam URL."
    # Keep the stream close to real time instead of processing a backlog of old frames.
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap, str(src), ""


def _placeholder_frame(message: str) -> bytes:
    img = np.full((360, 640, 3), 18, dtype=np.uint8)
    cv2.putText(img, message[:52], (28, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (226, 232, 240), 2, cv2.LINE_AA)
    ok, buf = cv2.imencode(".jpg", img)
    return buf.tobytes() if ok else b""


class LiveCameraManager:
    """Manages one active live camera pipeline at a time (shared safely across Flask requests)."""

    def __init__(self):
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._running = False
        self._mode = ""
        self._error = ""
        self._latest_jpeg: bytes = _placeholder_frame("Camera idle - click Start Live Camera")
        self._status: Dict[str, Any] = {}
        self._get_db_fn = None

    def set_db_provider(self, get_db_fn) -> None:
        self._get_db_fn = get_db_fn

    def is_running(self) -> bool:
        with self._lock:
            return self._running

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "running": self._running,
                "mode": self._mode,
                "error": self._error,
                **self._status,
            }

    def get_latest_jpeg(self) -> bytes:
        with self._lock:
            return self._latest_jpeg

    def start_crowd_session(
        self,
        source_str: str,
        zone_info: Dict[str, Any],
        event_name: str,
        is_overlapping: int = 0,
        overlap_group: str = "",
    ) -> Tuple[bool, str]:
        """Start live YOLO Crowd Monitoring on a webcam or IP stream."""
        self.stop_session(save_crowd=False)
        get_yolo_model()

        cap, norm_source, err_msg = _open_camera_capture(source_str)
        if cap is None:
            return False, err_msg

        with self._lock:
            self._stop_event.clear()
            self._running = True
            self._mode = "crowd"
            self._error = ""
            self._latest_jpeg = _placeholder_frame("Starting YOLO Live Crowd Camera...")
            self._status = {
                "zone_code": zone_info["zone_code"],
                "zone_name": zone_info["zone_name"],
                "event_name": event_name,
                "source": source_str,
                "started_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
                "current_count": 0,
                "max_count": 0,
                "frames_analysed": 0,
                "crowd_level": "Low",
                "is_overlapping": is_overlapping,
                "overlap_group": overlap_group,
            }
            self._crowd_state = {
                "zone_info": zone_info,
                "event_name": event_name,
                "is_overlapping": is_overlapping,
                "overlap_group": overlap_group,
                "started_at": self._status["started_at"],
                "start_time": time.time(),
                "frame_counts": [],
                "confidences": [],
                "raw_detections": 0,
                "max_crowd_count": 0,
                "peak_timestamp_sec": 0.0,
                "base_frame": None,
                "density_grid": None,
                "active_tracks": {},
                "next_track_id": 1,
                "frame_diag": 1.0,
                "sample_idx": 0,
            }

        self._thread = threading.Thread(target=self._run_crowd_loop, args=(cap,), daemon=True)
        self._thread.start()
        return True, "Live AI Crowd Monitoring started."

    def _run_crowd_loop(self, cap: cv2.VideoCapture) -> None:
        get_yolo_model()
        try:
            while not self._stop_event.is_set():
                ret, frame = cap.read()
                if not ret or frame is None:
                    with self._lock:
                        self._error = "Camera stream disconnected or returned empty frame."
                    break

                st = self._crowd_state
                zone_info = st["zone_info"]
                h, w = frame.shape[:2]
                if st["base_frame"] is None:
                    st["base_frame"] = frame.copy()
                    st["density_grid"] = np.zeros((h, w), dtype=np.float32)
                    st["frame_diag"] = math.hypot(w, h)

                proc = _enhance_low_light(frame) if zone_info.get("low_light") else frame
                conf_thresh = 0.20 if zone_info.get("low_light") else 0.28
                yolo_boxes = detect_persons_yolo(proc, conf_thresh=conf_thresh)

                detections: List[Tuple[float, float, float, float]] = []
                annotated = frame.copy()
                for x1, y1, x2, y2, conf in yolo_boxes:
                    cx = float((x1 + x2) / 2.0)
                    cy = float((y1 + y2) / 2.0)
                    bw = float(max(1.0, x2 - x1))
                    bh = float(max(1.0, y2 - y1))
                    detections.append((cx, cy, bw, bh))
                    st["confidences"].append(float(conf))

                    ix = int(np.clip(cx, 0, w - 1))
                    iy = int(np.clip(y1 + 0.7 * bh, 0, h - 1))
                    cv2.circle(st["density_grid"], (ix, iy), max(8, int(bw * 0.45)), 1.0, -1)
                    cv2.rectangle(annotated, (int(x1), int(y1)), (int(x2), int(y2)), (37, 99, 235), 2)

                count = len(detections)
                st["raw_detections"] += count
                st["frame_counts"].append(count)
                if count > st["max_crowd_count"]:
                    st["max_crowd_count"] = count
                    st["peak_timestamp_sec"] = round(time.time() - st["start_time"], 1)

                max_dist = st["frame_diag"] * 0.08
                st["active_tracks"], st["next_track_id"] = _match_tracks(
                    st["active_tracks"], detections, st["sample_idx"], max_dist, st["next_track_id"]
                )
                st["sample_idx"] += 1

                avg_c = sum(st["frame_counts"]) / len(st["frame_counts"])
                level = _classify_density(st["max_crowd_count"], avg_c, 0.5, zone_info)

                cv2.rectangle(annotated, (0, 0), (w, 34), (11, 37, 69), -1)
                hud = f"LIVE {zone_info['zone_code']} | Now: {count} | Peak: {st['max_crowd_count']} | {level}"
                cv2.putText(annotated, hud, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2, cv2.LINE_AA)

                ok, jpg = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 72])
                with self._lock:
                    if ok:
                        self._latest_jpeg = jpg.tobytes()
                    self._status["current_count"] = count
                    self._status["max_count"] = st["max_crowd_count"]
                    self._status["frames_analysed"] = st["sample_idx"]
                    self._status["crowd_level"] = level
        finally:
            cap.release()
            with self._lock:
                self._running = False

    def stop_crowd_and_save(self) -> Optional[Dict[str, Any]]:
        """Stop live crowd capture and save heatmap + metrics into crowd_analyses."""
        if not self._thread and not hasattr(self, "_crowd_state"):
            return None

        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=4.0)

        with self._lock:
            self._running = False
            st = getattr(self, "_crowd_state", None)
            self._latest_jpeg = _placeholder_frame("Live session saved & camera released")

        if not st or st["sample_idx"] == 0 or self._get_db_fn is None:
            return None

        zone_info = st["zone_info"]
        duration_sec = round(max(1.0, time.time() - st["start_time"]), 1)
        frame_diag = st["frame_diag"]
        move_threshold = frame_diag * 0.025
        moving_count = 0
        stationary_count = 0
        for tr in st["active_tracks"].values():
            pts = tr["positions"]
            if len(pts) < 2:
                stationary_count += 1
                continue
            net_disp = math.hypot(pts[-1][0] - pts[0][0], pts[-1][1] - pts[0][1])
            path_len = sum(
                math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1])
                for i in range(1, len(pts))
            )
            if max(net_disp, path_len * 0.6) >= move_threshold:
                moving_count += 1
            else:
                stationary_count += 1

        tracked_unique = max(st["max_crowd_count"], len(st["active_tracks"]))
        avg_crowd = round(sum(st["frame_counts"]) / len(st["frame_counts"]), 2)
        avg_conf = round((sum(st["confidences"]) / len(st["confidences"])) * 100.0, 1) if st["confidences"] else 0.0
        total_tracked = max(1, moving_count + stationary_count)
        crowd_level = _classify_density(st["max_crowd_count"], avg_crowd, moving_count / total_tracked, zone_info)
        congestion_areas = _describe_hotspots(st["density_grid"])
        movement_summary = (
            f"{moving_count} moving ({(moving_count / total_tracked) * 100:.0f}%), "
            f"{stationary_count} stationary/seated ({(stationary_count / total_tracked) * 100:.0f}%)."
        )
        recommendations = _generate_recommendations(
            zone_info=zone_info,
            crowd_level=crowd_level,
            max_count=st["max_crowd_count"],
            moving_count=moving_count,
            stationary_count=stationary_count,
            congestion_areas=congestion_areas,
        )
        heatmap_filename = _save_heatmap(
            base_frame=st["base_frame"],
            density_grid=st["density_grid"],
            zone_name=zone_info["zone_name"],
            crowd_level=crowd_level,
        )
        notes = f"Live Camera | Peak {st['max_crowd_count']} at {st['peak_timestamp_sec']:.1f}s | {movement_summary}"
        analysed_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        video_label = f"live_cam_{zone_info['zone_code']}_{datetime.now().strftime('%H%M%S')}"

        conn = self._get_db_fn()
        try:
            conn.execute(
                """
                INSERT INTO crowd_analyses (
                    video_label, zone_code, event_name, recorded_at, analysed_at,
                    people_detected, crowd_level, confidence, status, notes,
                    max_crowd_count, avg_crowd_count, raw_detections,
                    moving_count, stationary_count, heatmap_filename,
                    congestion_areas, movement_summary, recommendations,
                    overlap_group, is_overlapping_view, peak_timestamp_sec,
                    duration_sec, frames_analysed
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'Completed', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    video_label,
                    zone_info["zone_code"],
                    st["event_name"],
                    st["started_at"],
                    analysed_at,
                    int(tracked_unique),
                    crowd_level,
                    float(avg_conf),
                    notes,
                    int(st["max_crowd_count"]),
                    float(avg_crowd),
                    int(st["raw_detections"]),
                    int(moving_count),
                    int(stationary_count),
                    heatmap_filename,
                    congestion_areas,
                    movement_summary,
                    recommendations,
                    st["overlap_group"],
                    int(st["is_overlapping"]),
                    float(st["peak_timestamp_sec"]),
                    float(duration_sec),
                    int(st["sample_idx"]),
                ),
            )
            conn.commit()
        finally:
            conn.close()

        return {
            "zone_code": zone_info["zone_code"],
            "zone_name": zone_info["zone_name"],
            "people_detected": tracked_unique,
            "max_crowd_count": st["max_crowd_count"],
            "crowd_level": crowd_level,
            "recorded_date": st["started_at"][:10],
        }

    def start_phase1_session(
        self,
        source_str: str,
        camera_id: str,
        zone_code: str,
        session_name: str,
        min_hits: int = 2,
        reg_threshold: float = 0.36,
        low_threshold: float = 0.26,
        save_snapshots: bool = True,
    ) -> Tuple[bool, str]:
        """Start live Phase 1 Surveillance (YOLO + Face Recognition + Unique Crowd Count + Heatmap)."""
        self.stop_session(save_crowd=False)
        get_yolo_model()
        cap, norm_source, err_msg = _open_camera_capture(source_str)
        if cap is None:
            return False, err_msg

        zone_info = {"zone_code": zone_code, "zone_name": zone_code, "category": "gate", "low_light": 0, "seating_mixed": 0}
        if self._get_db_fn is not None:
            conn = self._get_db_fn()
            try:
                zrow = conn.execute("SELECT * FROM crowd_zones WHERE zone_code = ?", (zone_code,)).fetchone()
                if zrow is not None:
                    zone_info = dict(zrow)
            finally:
                conn.close()

        started_at = datetime.now().strftime("%Y-%m-%d %H:%M")
        with self._lock:
            self._stop_event.clear()
            self._running = True
            self._mode = "phase1"
            self._error = ""
            self._latest_jpeg = _placeholder_frame("Starting Live Face Recognition + Crowd Camera...")
            self._status = {
                "camera_id": camera_id,
                "zone_code": zone_code,
                "zone_name": zone_info.get("zone_name", zone_code),
                "session_name": session_name,
                "source": norm_source,
                "started_at": started_at,
                "frames_analysed": 0,
                "person_count": 0,
                "unique_total": 0,
                "unique_registered": 0,
                "unique_unregistered": 0,
                "max_count": 0,
                "crowd_level": "Low",
                "alerts_raised": 0,
                "attendance_marked": 0,
            }
            self._phase1_cfg = {
                "camera_id": camera_id,
                "zone_code": zone_code,
                "zone_info": zone_info,
                "session_name": session_name,
                "started_at": started_at,
                "start_time": time.time(),
                "min_hits": min_hits,
                "reg_threshold": reg_threshold,
                "low_threshold": low_threshold,
                "save_snapshots": save_snapshots,
            }
            self._phase1_crowd = {
                "frame_counts": [],
                "confidences": [],
                "raw_detections": 0,
                "max_crowd_count": 0,
                "peak_timestamp_sec": 0.0,
                "base_frame": None,
                "density_grid": None,
                "active_tracks": {},
                "next_track_id": 1,
                "frame_diag": 1.0,
                "sample_idx": 0,
                "unique_total": 0,
                "unique_registered_ids": set(),
                "unknown_seen_vecs": [],
                "low_seen_vecs": [],
            }

        self._thread = threading.Thread(target=self._run_phase1_loop, args=(cap,), daemon=True)
        self._thread.start()
        return True, f"Live Face Recognition & Crowd Monitoring started at {zone_info.get('zone_name', zone_code)}."

    def _run_phase1_loop(self, cap: cv2.VideoCapture) -> None:
        cfg = self._phase1_cfg
        st = self._phase1_crowd
        zone_info = cfg["zone_info"]
        hit_counts: Dict[str, int] = defaultdict(int)
        marked_set = set()
        frames = 0

        try:
            while not self._stop_event.is_set():
                ret, frame = cap.read()
                if not ret or frame is None:
                    with self._lock:
                        self._error = "Live camera stream disconnected."
                    break

                h, w = frame.shape[:2]
                if st["base_frame"] is None:
                    st["base_frame"] = frame.copy()
                    st["density_grid"] = np.zeros((h, w), dtype=np.float32)
                    st["frame_diag"] = math.hypot(w, h)

                conn = self._get_db_fn()
                try:
                    enrolled = load_active_enrolled_embeddings(conn)
                    res = process_surveillance_frame(
                        frame,
                        enrolled,
                        reg_threshold=cfg["reg_threshold"],
                        low_threshold=cfg["low_threshold"],
                    )

                    # Rule-based attendance + unique registered person deduplication
                    for hit in res["registered_hits"]:
                        pid = hit["person_id"]
                        st["unique_registered_ids"].add(pid)
                        hit_counts[pid] += 1
                        if hit_counts[pid] >= cfg["min_hits"]:
                            newly = record_rule_based_attendance(
                                conn,
                                person_id=pid,
                                session_name=cfg["session_name"],
                                zone_code=cfg["zone_code"],
                                camera_id=cfg["camera_id"],
                                confidence=hit["confidence"],
                                hit_count=hit_counts[pid],
                                actor="phase1-live-camera",
                            )
                            if newly and pid not in marked_set:
                                marked_set.add(pid)
                                with self._lock:
                                    self._status["attendance_marked"] += 1

                    # Deduplicate unknown/unregistered faces in RAM so repeat appearances count ONCE only
                    for uhit in res["unknown_hits"]:
                        feat = uhit.get("feature")
                        if feat is None:
                            continue
                        if not is_duplicate_face(feat, st["unknown_seen_vecs"], sim_thresh=0.36):
                            st["unknown_seen_vecs"].append(feat)
                            snap = save_alert_snapshot(res["annotated_frame"]) if cfg["save_snapshots"] else None
                            create_surveillance_alert(
                                conn,
                                alert_type="Unknown or Unregistered",
                                camera_id=cfg["camera_id"],
                                zone_code=cfg["zone_code"],
                                confidence=uhit["confidence"],
                                snapshot_filename=snap,
                                notes=f"Unique unregistered visitor #{len(st['unknown_seen_vecs'])} ({cfg['session_name']}).",
                            )
                            with self._lock:
                                self._status["alerts_raised"] += 1

                    # Deduplicate low-confidence faces in RAM too
                    for lhit in res["low_conf_hits"]:
                        feat = lhit.get("feature")
                        if feat is None:
                            continue
                        if not is_duplicate_face(feat, st["low_seen_vecs"], sim_thresh=0.36):
                            st["low_seen_vecs"].append(feat)
                            snap = save_alert_snapshot(res["annotated_frame"]) if cfg["save_snapshots"] else None
                            create_surveillance_alert(
                                conn,
                                alert_type="Low-Confidence Review",
                                camera_id=cfg["camera_id"],
                                zone_code=cfg["zone_code"],
                                confidence=lhit["confidence"],
                                snapshot_filename=snap,
                                notes=f"Low-confidence face #{len(st['low_seen_vecs'])} ({cfg['session_name']}); human review needed.",
                            )
                            with self._lock:
                                self._status["alerts_raised"] += 1
                finally:
                    conn.close()

                # Accumulate spatial density & movement for high-quality heatmap
                detections: List[Tuple[float, float, float, float]] = []
                for x1, y1, x2, y2, conf in res.get("yolo_boxes", []):
                    cx = float((x1 + x2) / 2.0)
                    cy = float((y1 + y2) / 2.0)
                    bw = float(max(1.0, x2 - x1))
                    bh = float(max(1.0, y2 - y1))
                    detections.append((cx, cy, bw, bh))
                    st["confidences"].append(float(conf))
                    ix = int(np.clip(cx, 0, w - 1))
                    iy = int(np.clip(y1 + 0.72 * bh, 0, h - 1))
                    cv2.circle(st["density_grid"], (ix, iy), max(12, int(bw * 0.48)), 1.0, -1)

                # If close-up face without YOLO body box, also add face location to heatmap
                if not detections:
                    for fx1, fy1, fx2, fy2 in res.get("face_boxes", []):
                        cx = float((fx1 + fx2) / 2.0)
                        cy = float((fy1 + fy2) / 2.0)
                        bw = float(max(1.0, fx2 - fx1))
                        bh = float(max(1.0, fy2 - fy1))
                        detections.append((cx, cy, bw, bh))
                        cv2.circle(st["density_grid"], (int(np.clip(cx, 0, w - 1)), int(np.clip(cy, 0, h - 1))), max(18, int(bw * 0.65)), 1.0, -1)

                cur_count = max(res["person_count"], len(detections))
                st["raw_detections"] += cur_count
                st["frame_counts"].append(cur_count)
                if cur_count > st["max_crowd_count"]:
                    st["max_crowd_count"] = cur_count
                    st["peak_timestamp_sec"] = round(time.time() - cfg["start_time"], 1)
                    # Keep sharpest peak frame for high-quality heatmap background
                    st["base_frame"] = frame.copy()

                max_dist = st["frame_diag"] * 0.08
                st["active_tracks"], st["next_track_id"] = _match_tracks(
                    st["active_tracks"], detections, st["sample_idx"], max_dist, st["next_track_id"]
                )
                st["sample_idx"] += 1

                unique_reg = len(st["unique_registered_ids"])
                unique_unreg = len(st["unknown_seen_vecs"]) + len(st["low_seen_vecs"])
                unique_total = max(unique_reg + unique_unreg, st["max_crowd_count"])
                st["unique_total"] = unique_total

                avg_c = sum(st["frame_counts"]) / len(st["frame_counts"])
                crowd_level = _classify_density(st["max_crowd_count"], avg_c, 0.5, zone_info)

                frames += 1
                annotated = res["annotated_frame"]
                cv2.rectangle(annotated, (0, 0), (w, 36), (11, 37, 69), -1)
                hud = (
                    f"LIVE {cfg['zone_code']} | Now:{cur_count} | Unique:{unique_total} "
                    f"(Reg:{unique_reg} Unreg:{unique_unreg}) | Peak:{st['max_crowd_count']} | {crowd_level}"
                )
                cv2.putText(annotated, hud[:78], (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (255, 255, 255), 2, cv2.LINE_AA)

                ok, jpg = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 85])
                with self._lock:
                    if ok:
                        self._latest_jpeg = jpg.tobytes()
                    self._status["frames_analysed"] = frames
                    self._status["person_count"] = cur_count
                    self._status["unique_total"] = unique_total
                    self._status["unique_registered"] = unique_reg
                    self._status["unique_unregistered"] = unique_unreg
                    self._status["max_count"] = st["max_crowd_count"]
                    self._status["crowd_level"] = crowd_level

                time.sleep(0.35)
        finally:
            cap.release()
            with self._lock:
                self._running = False

    def stop_phase1_and_save(self) -> Optional[Dict[str, Any]]:
        """Stop live Face Recognition + Crowd session, save high-quality heatmap, and purge RAM vectors."""
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=4.0)

        with self._lock:
            self._running = False
            cfg = getattr(self, "_phase1_cfg", None)
            st = getattr(self, "_phase1_crowd", None)
            self._latest_jpeg = _placeholder_frame("Session saved & high-quality heatmap generated")

        if not cfg or not st or st["sample_idx"] == 0 or self._get_db_fn is None:
            return None

        # Discard unmatched face vectors from RAM immediately
        unique_reg = len(st["unique_registered_ids"])
        unique_unreg = len(st["unknown_seen_vecs"]) + len(st["low_seen_vecs"])
        st["unknown_seen_vecs"].clear()
        st["low_seen_vecs"].clear()

        zone_info = cfg["zone_info"]
        duration_sec = round(max(1.0, time.time() - cfg["start_time"]), 1)
        move_threshold = st["frame_diag"] * 0.025
        moving_count = 0
        stationary_count = 0
        for tr in st["active_tracks"].values():
            pts = tr["positions"]
            if len(pts) < 2:
                stationary_count += 1
                continue
            net_disp = math.hypot(pts[-1][0] - pts[0][0], pts[-1][1] - pts[0][1])
            path_len = sum(
                math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1])
                for i in range(1, len(pts))
            )
            if max(net_disp, path_len * 0.6) >= move_threshold:
                moving_count += 1
            else:
                stationary_count += 1

        unique_total = max(st["unique_total"], st["max_crowd_count"], unique_reg + unique_unreg)
        avg_crowd = round(sum(st["frame_counts"]) / len(st["frame_counts"]), 2)
        avg_conf = round((sum(st["confidences"]) / len(st["confidences"])) * 100.0, 1) if st["confidences"] else 0.0
        total_tracked = max(1, moving_count + stationary_count)
        crowd_level = _classify_density(st["max_crowd_count"], avg_crowd, moving_count / total_tracked, zone_info)
        congestion_areas = _describe_hotspots(st["density_grid"])
        movement_summary = (
            f"{moving_count} moving ({(moving_count / total_tracked) * 100:.0f}%), "
            f"{stationary_count} stationary/seated ({(stationary_count / total_tracked) * 100:.0f}%)."
        )
        recommendations = _generate_recommendations(
            zone_info=zone_info,
            crowd_level=crowd_level,
            max_count=st["max_crowd_count"],
            moving_count=moving_count,
            stationary_count=stationary_count,
            congestion_areas=congestion_areas,
        )
        heatmap_filename = _save_heatmap(
            base_frame=st["base_frame"],
            density_grid=st["density_grid"],
            zone_name=zone_info.get("zone_name", cfg["zone_code"]),
            crowd_level=crowd_level,
            unique_count=unique_total,
        )
        notes = (
            f"Live Face+Crowd | Unique: {unique_total} (Reg: {unique_reg}, Unreg: {unique_unreg}) | "
            f"Peak {st['max_crowd_count']} at {st['peak_timestamp_sec']:.1f}s"
        )
        analysed_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        video_label = f"live_face_crowd_{cfg['zone_code']}_{datetime.now().strftime('%H%M%S')}"

        conn = self._get_db_fn()
        try:
            conn.execute(
                """
                INSERT INTO crowd_analyses (
                    video_label, zone_code, event_name, recorded_at, analysed_at,
                    people_detected, crowd_level, confidence, status, notes,
                    max_crowd_count, avg_crowd_count, raw_detections,
                    moving_count, stationary_count, heatmap_filename,
                    congestion_areas, movement_summary, recommendations,
                    overlap_group, is_overlapping_view, peak_timestamp_sec,
                    duration_sec, frames_analysed
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'Completed', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, '', 0, ?, ?, ?)
                """,
                (
                    video_label,
                    cfg["zone_code"],
                    cfg["session_name"],
                    cfg["started_at"],
                    analysed_at,
                    int(unique_total),
                    crowd_level,
                    float(avg_conf),
                    notes,
                    int(st["max_crowd_count"]),
                    float(avg_crowd),
                    int(st["raw_detections"]),
                    int(moving_count),
                    int(stationary_count),
                    heatmap_filename,
                    congestion_areas,
                    movement_summary,
                    recommendations,
                    float(st["peak_timestamp_sec"]),
                    float(duration_sec),
                    int(st["sample_idx"]),
                ),
            )
            conn.commit()
        finally:
            conn.close()

        return {
            "zone_code": cfg["zone_code"],
            "zone_name": zone_info.get("zone_name", cfg["zone_code"]),
            "people_detected": unique_total,
            "unique_registered": unique_reg,
            "unique_unregistered": unique_unreg,
            "max_crowd_count": st["max_crowd_count"],
            "crowd_level": crowd_level,
            "heatmap_filename": heatmap_filename,
            "recorded_date": cfg["started_at"][:10],
        }

    def stop_session(self, save_crowd: bool = False) -> Optional[Dict[str, Any]]:
        if save_crowd and self._mode == "crowd":
            return self.stop_crowd_and_save()
        if save_crowd and self._mode == "phase1":
            return self.stop_phase1_and_save()
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=4.0)
        with self._lock:
            self._running = False
            self._latest_jpeg = _placeholder_frame("Camera stopped")
        return None

    def start_fest_session(
        self,
        source_str: str,
        event_id: str,
        event_name: str,
        zone_code: str,
        zone_name: str,
        min_hits: int = 2,
        reg_threshold: float = 0.38,
        low_threshold: float = 0.28,
    ) -> Tuple[bool, str]:
        """Start live camera Fest Registered vs Unregistered Entry Tracking."""
        self.stop_session(save_crowd=False)
        get_yolo_model()
        cap, norm_source, err_msg = _open_camera_capture(source_str)
        if cap is None:
            return False, err_msg

        with self._lock:
            self._stop_event.clear()
            self._running = True
            self._mode = "fest"
            self._error = ""
            self._latest_jpeg = _placeholder_frame("Starting Live Fest Entry Camera...")
            self._status = {
                "event_id": event_id,
                "event_name": event_name,
                "zone_code": zone_code,
                "zone_name": zone_name,
                "source": source_str,
                "frames_analysed": 0,
                "person_count": 0,
                "registered_entered": 0,
                "unregistered_came": 0,
                "low_confidence": 0,
            }
            self._fest_cfg = {
                "event_id": event_id,
                "event_name": event_name,
                "zone_code": zone_code,
                "zone_name": zone_name,
                "source": source_str,
                "min_hits": min_hits,
                "reg_threshold": reg_threshold,
                "low_threshold": low_threshold,
            }

        self._thread = threading.Thread(target=self._run_fest_loop, args=(cap,), daemon=True)
        self._thread.start()
        return True, f"Live Fest Entry Tracking started for {event_name} at {zone_name}."

    def _run_fest_loop(self, cap: cv2.VideoCapture) -> None:
        cfg = self._fest_cfg
        hit_counts: Dict[str, int] = defaultdict(int)
        logged_reg = set()
        logged_non_fest = set()
        unknown_seen_vecs: List[np.ndarray] = []
        low_seen_vecs: List[np.ndarray] = []
        frames = 0
        zone_label = f"{cfg['zone_name']} ({cfg['zone_code']})"

        try:
            while not self._stop_event.is_set():
                ret, frame = cap.read()
                if not ret or frame is None:
                    with self._lock:
                        self._error = "Fest live camera stream disconnected."
                    break

                conn = self._get_db_fn()
                try:
                    enrolled, registered_ids = load_fest_registered_embeddings(conn, event_id=cfg["event_id"])
                    res = process_surveillance_frame(
                        frame,
                        enrolled,
                        reg_threshold=cfg["reg_threshold"],
                        low_threshold=cfg["low_threshold"],
                    )
                    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    now_ts = time.time()

                    for hit in res["registered_hits"]:
                        pid = hit["person_id"]
                        hit_counts[pid] += 1
                        if hit_counts[pid] >= cfg["min_hits"]:
                            if pid.strip().lower() in registered_ids:
                                if pid not in logged_reg:
                                    logged_reg.add(pid)
                                    create_fest_entry_log(
                                        conn,
                                        event_id=cfg["event_id"],
                                        event_name=cfg["event_name"],
                                        zone_code=cfg["zone_code"],
                                        camera_source=cfg["source"],
                                        classification="Registered",
                                        confidence=hit["confidence"],
                                        person_id=pid,
                                        student_name=hit["full_name"],
                                        prn=pid,
                                        notes="Verified live registered fest student entry.",
                                        detected_at=now_str,
                                    )
                                    with self._lock:
                                        self._status["registered_entered"] += 1
                            else:
                                if pid not in logged_non_fest:
                                    logged_non_fest.add(pid)
                                    snap = save_fest_snapshot(res["annotated_frame"], zone_label, "Unregistered (Not in Event)", now_str)
                                    create_fest_entry_log(
                                        conn,
                                        event_id=cfg["event_id"],
                                        event_name=cfg["event_name"],
                                        zone_code=cfg["zone_code"],
                                        camera_source=cfg["source"],
                                        classification="Unregistered",
                                        confidence=hit["confidence"],
                                        person_id=pid,
                                        student_name=hit["full_name"],
                                        prn=pid,
                                        snapshot_filename=snap,
                                        notes=f"Enrolled profile, NOT registered for {cfg['event_name']}.",
                                        detected_at=now_str,
                                    )
                                    with self._lock:
                                        self._status["unregistered_came"] += 1

                    for uhit in res["unknown_hits"]:
                        feat = uhit.get("feature")
                        if feat is None or is_duplicate_face(feat, unknown_seen_vecs, sim_thresh=0.36):
                            continue
                        unknown_seen_vecs.append(feat)
                        snap = save_fest_snapshot(res["annotated_frame"], zone_label, "Unregistered (Unknown)", now_str)
                        create_fest_entry_log(
                            conn,
                            event_id=cfg["event_id"],
                            event_name=cfg["event_name"],
                            zone_code=cfg["zone_code"],
                            camera_source=cfg["source"],
                            classification="Unregistered",
                            confidence=uhit["confidence"],
                            snapshot_filename=snap,
                            notes=f"Unique unknown/unregistered person #{len(unknown_seen_vecs)} in live fest camera.",
                            detected_at=now_str,
                        )
                        with self._lock:
                            self._status["unregistered_came"] += 1

                    for lhit in res["low_conf_hits"]:
                        feat = lhit.get("feature")
                        if feat is None or is_duplicate_face(feat, low_seen_vecs, sim_thresh=0.36):
                            continue
                        low_seen_vecs.append(feat)
                        snap = save_fest_snapshot(res["annotated_frame"], zone_label, "Low-Confidence", now_str)
                        create_fest_entry_log(
                            conn,
                            event_id=cfg["event_id"],
                            event_name=cfg["event_name"],
                            zone_code=cfg["zone_code"],
                            camera_source=cfg["source"],
                            classification="Low-Confidence",
                            confidence=lhit["confidence"],
                            person_id=lhit.get("person_id"),
                            snapshot_filename=snap,
                            notes="Low-confidence face match; review snapshot.",
                            detected_at=now_str,
                        )
                        with self._lock:
                            self._status["low_confidence"] += 1
                finally:
                    conn.close()

                frames += 1
                annotated = res["annotated_frame"]
                h, w = annotated.shape[:2]
                cv2.rectangle(annotated, (0, 0), (w, 34), (11, 37, 69), -1)
                hud = (
                    f"FEST LIVE {cfg['zone_code']} | Reg: {self._status['registered_entered']} | "
                    f"Unreg: {self._status['unregistered_came']} | Low: {self._status['low_confidence']}"
                )
                cv2.putText(annotated, hud[:74], (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (255, 255, 255), 2, cv2.LINE_AA)

                ok, jpg = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 80])
                with self._lock:
                    if ok:
                        self._latest_jpeg = jpg.tobytes()
                    self._status["frames_analysed"] = frames
                    self._status["person_count"] = res["person_count"]

                time.sleep(0.35)
        finally:
            unknown_seen_vecs.clear()
            low_seen_vecs.clear()
            cap.release()
            with self._lock:
                self._running = False


LIVE_CAMERA = LiveCameraManager()
