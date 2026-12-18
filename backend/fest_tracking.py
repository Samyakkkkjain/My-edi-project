"""Flask routes for Fest Registered vs Unregistered Entry Tracking inside AI Crowd Monitoring."""

import io
import os
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List
from urllib.parse import urlencode

import cv2
import numpy as np
from flask import (
    Blueprint,
    Response,
    abort,
    jsonify,
    redirect,
    render_template,
    request,
    send_from_directory,
    session,
    url_for,
)
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Image as RLImage, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from werkzeug.utils import secure_filename

from face_pipeline import extract_best_face_embedding, run_fest_clip_analysis
from live_camera import LIVE_CAMERA
from surveillance_db import (
    FEST_SNAPSHOTS_DIR,
    ensure_phase1_schema,
    enroll_person_with_consent,
    get_fest_entry_stats,
    log_audit,
    query_fest_entry_logs,
)
from zones_seed import ensure_crowd_schema_and_seed

fest_bp = Blueprint("fest_bp", __name__)
_GET_DB_FN = None
ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}


def configure_fest_module(app, get_db_connection_fn) -> None:
    """Ensure DB schema and register fest_bp."""
    global _GET_DB_FN
    _GET_DB_FN = get_db_connection_fn
    LIVE_CAMERA.set_db_provider(_GET_DB_FN)

    conn = _GET_DB_FN()
    try:
        ensure_crowd_schema_and_seed(conn)
        ensure_phase1_schema(conn)
    finally:
        conn.close()

    if "fest_bp" not in app.blueprints:
        app.register_blueprint(fest_bp)


def _require_admin():
    if not session.get("admin_logged_in"):
        return redirect(url_for("admin_login"))
    return None


def _resolve_event_name(conn, event_id: str) -> str:
    if not event_id or event_id == "ALL":
        return "All Fest Events"
    row = conn.execute("SELECT event_name FROM events WHERE event_id = ?", (event_id,)).fetchone()
    return row["event_name"] if row else event_id


@fest_bp.route("/admin-crowd-monitoring/fest-tracking")
def fest_tracking_dashboard():
    auth = _require_admin()
    if auth is not None:
        return auth

    event_id = request.args.get("event_id", "ALL").strip() or "ALL"
    date_filter = request.args.get("date", "").strip()
    zone_code = request.args.get("zone_code", "").strip()
    classification = request.args.get("classification", "").strip()

    conn = _GET_DB_FN()
    try:
        ensure_crowd_schema_and_seed(conn)
        ensure_phase1_schema(conn)

        events = [dict(r) for r in conn.execute("SELECT event_id, event_name FROM events ORDER BY id DESC").fetchall()]
        zones = [dict(r) for r in conn.execute("SELECT zone_code, zone_name, parent_zone FROM crowd_zones WHERE is_active = 1 ORDER BY id").fetchall()]
        registrations_list = [
            dict(r)
            for r in conn.execute(
                """
                SELECT r.id, r.name, r.prn, r.email, r.event_id, r.checked_in,
                       COALESCE(e.event_name, r.event_id) AS event_name
                FROM registrations r
                LEFT JOIN events e ON r.event_id = e.event_id
                ORDER BY r.id DESC
                """
            ).fetchall()
        ]
        dates = [
            r["detected_date"]
            for r in conn.execute("SELECT DISTINCT detected_date FROM fest_entry_logs ORDER BY detected_date DESC").fetchall()
        ]

        stats = get_fest_entry_stats(conn, event_id=event_id, date_filter=date_filter, zone_code=zone_code)
        logs = query_fest_entry_logs(
            conn,
            event_id=event_id,
            date_filter=date_filter,
            zone_code=zone_code,
            classification=classification,
        )
        snapshot_logs = [l for l in logs if l["classification"] in ("Unregistered", "Low-Confidence") and l.get("snapshot_filename")]
    finally:
        conn.close()

    filters = {
        "event_id": event_id,
        "date": date_filter,
        "zone_code": zone_code,
        "classification": classification,
    }
    query_str = urlencode({k: v for k, v in filters.items() if v})

    return render_template(
        "fest_tracking.html",
        events=events,
        zones=zones,
        registrations_list=registrations_list,
        dates=dates,
        stats=stats,
        logs=logs,
        snapshot_logs=snapshot_logs,
        filters=filters,
        query_str=query_str,
        live_status=LIVE_CAMERA.get_status(),
        message=request.args.get("msg", "").strip(),
        error=request.args.get("err", "").strip(),
    )


@fest_bp.route("/admin-crowd-monitoring/fest-tracking/enrol-student", methods=["POST"])
def enrol_fest_student():
    auth = _require_admin()
    if auth is not None:
        return auth

    reg_id = request.form.get("registration_id", "").strip()
    consent_ok = request.form.get("consent_given")
    photos = request.files.getlist("photos")

    if not reg_id:
        return redirect(url_for("fest_bp.fest_tracking_dashboard", err="Please choose a registered fest student."))
    if not consent_ok:
        return redirect(url_for("fest_bp.fest_tracking_dashboard", err="Volunteer consent confirmation is required."))

    conn = _GET_DB_FN()
    try:
        reg = conn.execute("SELECT name, prn, event_id FROM registrations WHERE id = ?", (reg_id,)).fetchone()
        if reg is None:
            return redirect(url_for("fest_bp.fest_tracking_dashboard", err="Registration record not found."))

        extracted = []
        for photo in photos:
            if not photo or not photo.filename:
                continue
            raw = np.frombuffer(photo.read(), dtype=np.uint8)
            img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
            if img is None:
                continue
            vec = extract_best_face_embedding(img)
            if vec is not None:
                extracted.append((secure_filename(photo.filename) or "fest_photo.jpg", vec))

        if not extracted:
            return redirect(url_for("fest_bp.fest_tracking_dashboard", err="No clear face detected in uploaded photo(s)."))

        enroll_person_with_consent(
            conn,
            person_id=reg["prn"].strip(),
            full_name=reg["name"].strip(),
            role="Fest Registered Student",
            embeddings=extracted,
            actor="admin-fest",
        )
        return redirect(
            url_for(
                "fest_bp.fest_tracking_dashboard",
                event_id=reg["event_id"],
                msg=f"Linked face embedding(s) for Fest Registered Student {reg['name']} (PRN: {reg['prn']}).",
            )
        )
    finally:
        conn.close()


@fest_bp.route("/admin-crowd-monitoring/fest-tracking/live/start", methods=["POST"])
def start_fest_live():
    auth = _require_admin()
    if auth is not None:
        return auth

    source = request.form.get("camera_source", "0").strip() or "0"
    event_id = request.form.get("event_id", "ALL").strip() or "ALL"
    zone_code = request.form.get("zone_code", "G01").strip() or "G01"
    min_hits = max(1, int(request.form.get("min_hits", 2) or 2))
    reg_thresh = float(request.form.get("reg_threshold", 0.38) or 0.38)
    low_thresh = float(request.form.get("low_threshold", 0.28) or 0.28)

    conn = _GET_DB_FN()
    try:
        zrow = conn.execute("SELECT zone_name FROM crowd_zones WHERE zone_code = ?", (zone_code,)).fetchone()
        zone_name = zrow["zone_name"] if zrow else zone_code
        event_name = _resolve_event_name(conn, event_id)
    finally:
        conn.close()

    ok, msg = LIVE_CAMERA.start_fest_session(
        source_str=source,
        event_id=event_id,
        event_name=event_name,
        zone_code=zone_code,
        zone_name=zone_name,
        min_hits=min_hits,
        reg_threshold=reg_thresh,
        low_threshold=low_thresh,
    )
    if ok:
        return redirect(url_for("fest_bp.fest_tracking_dashboard", event_id=event_id, zone_code=zone_code, msg=msg))
    return redirect(url_for("fest_bp.fest_tracking_dashboard", event_id=event_id, err=msg))


@fest_bp.route("/admin-crowd-monitoring/fest-tracking/live/stop", methods=["POST"])
def stop_fest_live():
    auth = _require_admin()
    if auth is not None:
        return auth
    LIVE_CAMERA.stop_session(save_crowd=False)
    return redirect(url_for("fest_bp.fest_tracking_dashboard", msg="Live Fest Entry Camera stopped. Logs and snapshots remain saved for future review."))


@fest_bp.route("/admin-crowd-monitoring/fest-tracking/live/status")
def fest_live_status():
    if not session.get("admin_logged_in"):
        return jsonify({"error": "unauthorized"}), 401
    return jsonify(LIVE_CAMERA.get_status())


@fest_bp.route("/admin-crowd-monitoring/fest-tracking/live/feed")
def fest_live_feed():
    auth = _require_admin()
    if auth is not None:
        return auth

    def generate():
        while True:
            frame_bytes = LIVE_CAMERA.get_latest_jpeg()
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
            if not LIVE_CAMERA.is_running():
                break
            time.sleep(0.30)

    return Response(generate(), mimetype="multipart/x-mixed-replace; boundary=frame")


@fest_bp.route("/admin-crowd-monitoring/fest-tracking/upload-clip", methods=["POST"])
def upload_fest_clip():
    auth = _require_admin()
    if auth is not None:
        return auth

    upload = request.files.get("clip")
    event_id = request.form.get("event_id", "ALL").strip() or "ALL"
    zone_code = request.form.get("zone_code", "G01").strip() or "G01"
    recorded_at = request.form.get("recorded_at", "").strip()
    reg_thresh = float(request.form.get("reg_threshold", 0.38) or 0.38)
    low_thresh = float(request.form.get("low_threshold", 0.28) or 0.28)

    if not upload or not upload.filename:
        return redirect(url_for("fest_bp.fest_tracking_dashboard", err="Please choose a video clip to analyse."))

    safe_name = secure_filename(upload.filename) or "fest_clip.mp4"
    ext = Path(safe_name).suffix.lower() or ".mp4"
    if ext not in ALLOWED_VIDEO_EXTENSIONS:
        return redirect(url_for("fest_bp.fest_tracking_dashboard", err=f"Unsupported clip format: {ext}"))

    tmp_path = None
    conn = _GET_DB_FN()
    try:
        zrow = conn.execute("SELECT zone_name FROM crowd_zones WHERE zone_code = ?", (zone_code,)).fetchone()
        zone_name = zrow["zone_name"] if zrow else zone_code
        event_name = _resolve_event_name(conn, event_id)

        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
            tmp_path = Path(tmp.name)
        upload.save(str(tmp_path))

        res = run_fest_clip_analysis(
            conn,
            video_path=tmp_path,
            event_id=event_id,
            event_name=event_name,
            zone_code=zone_code,
            zone_name=zone_name,
            camera_source=safe_name,
            recorded_at=recorded_at,
            reg_threshold=reg_thresh,
            low_threshold=low_thresh,
        )
        log_audit(
            conn,
            "admin",
            "FEST_CLIP_ANALYSED",
            f"{event_id}@{zone_code}",
            f"Clip {safe_name} deleted; Reg={res['registered_logged']}, Unreg={res['unregistered_logged']}, LowConf={res['low_conf_logged']}.",
        )
        conn.commit()
    except Exception as exc:
        return redirect(url_for("fest_bp.fest_tracking_dashboard", err=f"Fest clip analysis failed: {exc}"))
    finally:
        conn.close()
        if tmp_path is not None and tmp_path.exists():
            try:
                os.remove(tmp_path)
            except OSError:
                pass

    return redirect(
        url_for(
            "fest_bp.fest_tracking_dashboard",
            event_id=event_id,
            msg=(
                f"Analysed '{safe_name}' (original video deleted). Logged: "
                f"{res['registered_logged']} Registered, {res['unregistered_logged']} Unregistered, "
                f"{res['low_conf_logged']} Low-Confidence."
            ),
        )
    )


@fest_bp.route("/admin-crowd-monitoring/fest-tracking/snapshot/<filename>")
def serve_fest_snapshot(filename: str):
    auth = _require_admin()
    if auth is not None:
        return auth
    safe = secure_filename(filename)
    if not safe or not (FEST_SNAPSHOTS_DIR / safe).exists():
        abort(404)
    return send_from_directory(str(FEST_SNAPSHOTS_DIR), safe)


@fest_bp.route("/admin-crowd-monitoring/fest-tracking/review/<int:log_id>", methods=["POST"])
def review_fest_entry(log_id: int):
    auth = _require_admin()
    if auth is not None:
        return auth

    status = request.form.get("review_status", "Confirmed Unregistered Visitor").strip()
    notes = request.form.get("notes", "").strip()
    conn = _GET_DB_FN()
    try:
        conn.execute(
            """
            UPDATE fest_entry_logs
            SET review_status = ?,
                notes = CASE WHEN ? != '' THEN ? ELSE notes END
            WHERE id = ?
            """,
            (status, notes, notes, log_id),
        )
        log_audit(conn, "admin", "FEST_ENTRY_REVIEWED", f"fest_log#{log_id}", f"{status} {notes}".strip())
        conn.commit()
    finally:
        conn.close()
    return redirect(url_for("fest_bp.fest_tracking_dashboard", msg=f"Updated entry #{log_id} to '{status}'."))


@fest_bp.route("/admin-crowd-monitoring/fest-tracking/delete/<int:log_id>", methods=["POST"])
def delete_fest_entry(log_id: int):
    auth = _require_admin()
    if auth is not None:
        return auth

    conn = _GET_DB_FN()
    try:
        row = conn.execute("SELECT snapshot_filename FROM fest_entry_logs WHERE id = ?", (log_id,)).fetchone()
        if row and row["snapshot_filename"]:
            fpath = FEST_SNAPSHOTS_DIR / secure_filename(row["snapshot_filename"])
            if fpath.exists():
                try:
                    os.remove(fpath)
                except OSError:
                    pass
        conn.execute("DELETE FROM fest_entry_logs WHERE id = ?", (log_id,))
        conn.commit()
    finally:
        conn.close()
    return redirect(url_for("fest_bp.fest_tracking_dashboard", msg=f"Deleted fest entry #{log_id}."))


@fest_bp.route("/admin-crowd-monitoring/fest-tracking/pdf")
def export_fest_pdf():
    auth = _require_admin()
    if auth is not None:
        return auth

    event_id = request.args.get("event_id", "ALL").strip() or "ALL"
    date_filter = request.args.get("date", "").strip()
    zone_code = request.args.get("zone_code", "").strip()
    classification = request.args.get("classification", "").strip()

    conn = _GET_DB_FN()
    try:
        event_name = _resolve_event_name(conn, event_id)
        stats = get_fest_entry_stats(conn, event_id=event_id, date_filter=date_filter, zone_code=zone_code)
        logs = query_fest_entry_logs(
            conn,
            event_id=event_id,
            date_filter=date_filter,
            zone_code=zone_code,
            classification=classification,
        )
    finally:
        conn.close()

    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=36, rightMargin=36, topMargin=38, bottomMargin=38)
    base = getSampleStyleSheet()
    navy = colors.HexColor("#0b2545")
    border = colors.HexColor("#cbd5e1")
    light_bg = colors.HexColor("#f1f5f9")
    h2 = ParagraphStyle("FH2", parent=base["Heading2"], fontSize=12, textColor=colors.HexColor("#1d4e89"), spaceBefore=10, spaceAfter=6)
    body = ParagraphStyle("FBody", parent=base["Normal"], fontSize=9, leading=13)

    story: List[Any] = [
        Paragraph("VIT Fest Entry Tracking — Registered vs. Unregistered Report", ParagraphStyle("FT", parent=base["Title"], fontSize=16, textColor=navy, alignment=0)),
        Paragraph(f"Event: {event_name} | Date Filter: {date_filter or 'All Dates'} | Zone: {zone_code or 'All Regions'} | Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}", body),
        Spacer(1, 8),
        Paragraph("1. Fest Entry Counts Summary", h2),
    ]

    kv = Table(
        [
            ["Total Registered Students for Fest", str(stats["total_registered_for_fest"])],
            ["Registered Students Entered (AI Face Match)", str(stats["registered_entered_ai"])],
            ["Registered Students Checked-In (QR Ticket)", str(stats["qr_checked_in"])],
            ["Unregistered People Came for Fest", str(stats["unregistered_came"])],
            ["Low-Confidence Detections Flagged", str(stats["low_confidence_count"])],
        ],
        colWidths=[3.0 * inch, 3.6 * inch],
    )
    kv.setStyle(TableStyle([("BACKGROUND", (0, 0), (0, -1), light_bg), ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"), ("FONTSIZE", (0, 0), (-1, -1), 9), ("GRID", (0, 0), (-1, -1), 0.5, border), ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
    story.append(kv)

    story.append(Paragraph("2. Persistent Entry Logs (Registered, Unregistered & Low-Confidence)", h2))
    if logs:
        rows = [["Log ID", "Status", "Time", "Location", "Student / PRN", "Conf", "Review"]] + [
            [
                l["log_uid"],
                l["classification"],
                l["detected_at"],
                f"{l['zone_name']} ({l['zone_code']})",
                f"{l.get('student_name') or '-'} ({l.get('prn') or '-'})",
                f"{l['confidence']:.2f}",
                l["review_status"],
            ]
            for l in logs[:40]
        ]
        tbl = Table(rows, colWidths=[0.75 * inch, 0.85 * inch, 1.1 * inch, 1.35 * inch, 1.15 * inch, 0.45 * inch, 0.95 * inch], repeatRows=1)
        tbl.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), navy), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), ("FONTSIZE", (0, 0), (-1, -1), 7.5), ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, light_bg]), ("GRID", (0, 0), (-1, -1), 0.5, border)]))
        story.append(tbl)
    else:
        story.append(Paragraph("No fest entry logs found for selected filters.", body))

    # Embed up to 6 snapshots of Unknown / Low-Confidence people with Time & Location
    snaps = [l for l in logs if l["classification"] in ("Unregistered", "Low-Confidence") and l.get("snapshot_filename")][:6]
    if snaps:
        story.append(Paragraph("3. Snapshots of Unknown / Unregistered & Low-Confidence People", h2))
        for s in snaps:
            fpath = FEST_SNAPSHOTS_DIR / secure_filename(s["snapshot_filename"])
            if fpath.exists():
                story.append(Paragraph(f"<b>{s['log_uid']} — {s['classification']}</b> | Time: {s['detected_at']} | Location: {s['zone_name']} ({s['zone_code']}) | {s['notes']}", body))
                img = RLImage(str(fpath))
                scale = min((5.8 * inch) / img.imageWidth, (2.4 * inch) / img.imageHeight)
                img.drawWidth = img.imageWidth * scale
                img.drawHeight = img.imageHeight * scale
                story.append(img)
                story.append(Spacer(1, 8))

    doc.build(story)
    return Response(
        buf.getvalue(),
        mimetype="application/pdf",
        headers={"Content-Disposition": 'attachment; filename="fest_registered_vs_unregistered_report.pdf"'},
    )
