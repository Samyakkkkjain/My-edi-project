"""Flask routes and controllers for AI Crowd Monitoring."""

import os
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Tuple
from urllib.parse import urlencode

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
from werkzeug.utils import secure_filename

from crowd_analytics import (
    TIME_PERIODS,
    compute_aggregates,
    get_filter_options,
    query_filtered_analyses,
    render_chart_png,
)
from crowd_pdf import (
    build_complete_day_pdf,
    build_individual_video_pdf,
    build_region_report_pdf,
)
from live_camera import LIVE_CAMERA
from yolo_processor import HEATMAPS_DIR, analyse_video
from zones_seed import ensure_crowd_schema_and_seed

ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}

crowd_bp = Blueprint("crowd_bp", __name__)

_GET_DB_FN = None


def configure_crowd_module(app, get_db_connection_fn) -> None:
    """Initialize DB schema/zones, register blueprint, and attach crowd_dashboard."""
    global _GET_DB_FN
    _GET_DB_FN = get_db_connection_fn
    LIVE_CAMERA.set_db_provider(_GET_DB_FN)

    conn = _GET_DB_FN()
    try:
        ensure_crowd_schema_and_seed(conn)
    finally:
        conn.close()

    if "crowd_bp" not in app.blueprints:
        app.register_blueprint(crowd_bp)
    app.view_functions["crowd_dashboard"] = crowd_dashboard_view


def _require_admin():
    if not session.get("admin_logged_in"):
        return redirect(url_for("admin_login"))
    return None


def _extract_filters() -> Dict[str, str]:
    return {
        "date": request.args.get("date", "").strip(),
        "building": request.args.get("building", "").strip(),
        "zone_code": request.args.get("zone_code", "").strip(),
        "event_name": request.args.get("event_name", "").strip(),
        "time_period": request.args.get("time_period", "all").strip() or "all",
    }


def _filters_description(filters: Dict[str, str]) -> str:
    parts = []
    parts.append(f"Date: {filters['date'] or 'All Dates'}")
    if filters["building"]:
        parts.append(f"Building: {filters['building']}")
    if filters["zone_code"]:
        parts.append(f"Region: {filters['zone_code']}")
    if filters["event_name"]:
        parts.append(f"Event: {filters['event_name']}")
    parts.append(f"Time: {TIME_PERIODS.get(filters['time_period'], 'All Day')}")
    return " | ".join(parts)


def crowd_dashboard_view():
    auth = _require_admin()
    if auth is not None:
        return auth

    filters = _extract_filters()
    conn = _GET_DB_FN()
    try:
        ensure_crowd_schema_and_seed(conn)
        options = get_filter_options(conn)
        records = query_filtered_analyses(
            conn,
            date_filter=filters["date"],
            building_filter=filters["building"],
            zone_filter=filters["zone_code"],
            event_filter=filters["event_name"],
            time_period=filters["time_period"],
        )
        aggregates = compute_aggregates(records)
        total_zones = len(options["zones"])
    finally:
        conn.close()

    query_str = urlencode({k: v for k, v in filters.items() if v})
    message = request.args.get("msg", "").strip()
    error = request.args.get("err", "").strip()

    return render_template(
        "crowd_monitoring.html",
        total_analyses=aggregates["summary"]["total_videos"],
        total_zones=total_zones,
        recent_analyses=records,
        summary=aggregates["summary"],
        location_rows=aggregates["location_rows"],
        options=options,
        filters=filters,
        query_str=query_str,
        live_status=LIVE_CAMERA.get_status(),
        message=message,
        error=error,
    )


@crowd_bp.route("/admin-crowd-monitoring/upload", methods=["POST"])
def upload_and_analyse():
    auth = _require_admin()
    if auth is not None:
        return auth

    files = request.files.getlist("videos")
    zone_code = request.form.get("zone_code", "").strip()
    event_name = request.form.get("event_name", "").strip()
    recorded_at = request.form.get("recorded_at", "").strip()
    is_overlapping = 1 if request.form.get("is_overlapping_view") else 0
    overlap_group = request.form.get("overlap_group", "").strip()

    valid_files = [f for f in files if f and f.filename]
    if not valid_files:
        return redirect(url_for("crowd_dashboard", err="Please select at least one video file to upload."))
    if not zone_code:
        return redirect(url_for("crowd_dashboard", err="Please select a campus building and specific region."))

    conn = _GET_DB_FN()
    try:
        zone_row = conn.execute(
            "SELECT * FROM crowd_zones WHERE zone_code = ? AND is_active = 1",
            (zone_code,),
        ).fetchone()
        if zone_row is None:
            return redirect(url_for("crowd_dashboard", err="Invalid campus region selected."))
        zone_info = dict(zone_row)

        if not recorded_at:
            recorded_at_clean = datetime.now().strftime("%Y-%m-%d %H:%M")
        else:
            recorded_at_clean = recorded_at.replace("T", " ")

        processed_count = 0
        errors = []

        for upload in valid_files:
            safe_name = secure_filename(upload.filename) or "uploaded_video.mp4"
            ext = Path(safe_name).suffix.lower() or ".mp4"
            if ext not in ALLOWED_VIDEO_EXTENSIONS:
                errors.append(f"{safe_name}: unsupported format ({ext})")
                continue

            tmp_path = None
            try:
                with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
                    tmp_path = Path(tmp.name)
                upload.save(str(tmp_path))

                result = analyse_video(tmp_path, zone_info)
                analysed_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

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
                        safe_name,
                        zone_code,
                        event_name,
                        recorded_at_clean,
                        analysed_at,
                        result["people_detected"],
                        result["crowd_level"],
                        result["confidence"],
                        result["notes"],
                        result["max_crowd_count"],
                        result["avg_crowd_count"],
                        result["raw_detections"],
                        result["moving_count"],
                        result["stationary_count"],
                        result["heatmap_filename"],
                        result["congestion_areas"],
                        result["movement_summary"],
                        result["recommendations"],
                        overlap_group,
                        is_overlapping,
                        result["peak_timestamp_sec"],
                        result["duration_sec"],
                        result["frames_analysed"],
                    ),
                )
                conn.commit()
                processed_count += 1
            except Exception as exc:
                errors.append(f"{safe_name}: {exc}")
            finally:
                # Important data-handling rule: delete original uploaded video immediately
                if tmp_path is not None and tmp_path.exists():
                    try:
                        os.remove(tmp_path)
                    except OSError:
                        pass

        target_date = recorded_at_clean[:10]
        if processed_count and not errors:
            msg = (
                f"Analysed {processed_count} video(s) for {zone_info['zone_name']} ({zone_code}) "
                "using YOLO. Original video(s) deleted; analysis & heatmaps saved."
            )
            return redirect(url_for("crowd_dashboard", date=target_date, msg=msg))
        if processed_count and errors:
            msg = f"Analysed {processed_count} video(s). Warnings: {'; '.join(errors)}"
            return redirect(url_for("crowd_dashboard", date=target_date, msg=msg))
        return redirect(url_for("crowd_dashboard", err=f"Video processing failed: {'; '.join(errors)}"))
    finally:
        conn.close()


@crowd_bp.route("/admin-crowd-monitoring/chart/<chart_name>.png")
def crowd_chart_png(chart_name: str):
    auth = _require_admin()
    if auth is not None:
        return auth

    filters = _extract_filters()
    conn = _GET_DB_FN()
    try:
        records = query_filtered_analyses(
            conn,
            date_filter=filters["date"],
            building_filter=filters["building"],
            zone_filter=filters["zone_code"],
            event_filter=filters["event_name"],
            time_period=filters["time_period"],
        )
        aggregates = compute_aggregates(records)
    finally:
        conn.close()

    png_bytes = render_chart_png(chart_name, aggregates)
    return Response(
        png_bytes,
        mimetype="image/png",
        headers={"Cache-Control": "no-store, max-age=0"},
    )


@crowd_bp.route("/admin-crowd-monitoring/heatmap/<filename>")
def serve_heatmap(filename: str):
    auth = _require_admin()
    if auth is not None:
        return auth

    safe_file = secure_filename(filename)
    if not safe_file or not (HEATMAPS_DIR / safe_file).exists():
        abort(404)
    return send_from_directory(str(HEATMAPS_DIR), safe_file)


@crowd_bp.route("/admin-crowd-monitoring/report/video/<int:analysis_id>/pdf")
def download_video_pdf(analysis_id: int):
    auth = _require_admin()
    if auth is not None:
        return auth

    conn = _GET_DB_FN()
    try:
        row = conn.execute(
            """
            SELECT
                a.*,
                COALESCE(z.zone_name, a.zone_code) AS zone_name,
                COALESCE(z.parent_zone, 'Other Campus Areas') AS parent_zone
            FROM crowd_analyses AS a
            LEFT JOIN crowd_zones AS z ON a.zone_code = z.zone_code
            WHERE a.id = ?
            """,
            (analysis_id,),
        ).fetchone()
        if row is None:
            abort(404)
        record = dict(row)
    finally:
        conn.close()

    pdf_bytes = build_individual_video_pdf(record)
    fname = f"video_report_{record['zone_code']}_{analysis_id}.pdf"
    return Response(
        pdf_bytes,
        mimetype="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{fname}"'},
    )


@crowd_bp.route("/admin-crowd-monitoring/report/region/<zone_code>/pdf")
def download_region_pdf(zone_code: str):
    auth = _require_admin()
    if auth is not None:
        return auth

    filters = _extract_filters()
    conn = _GET_DB_FN()
    try:
        zone_row = conn.execute(
            "SELECT * FROM crowd_zones WHERE zone_code = ?",
            (zone_code,),
        ).fetchone()
        if zone_row is None:
            abort(404)
        zone_info = dict(zone_row)
        records = query_filtered_analyses(
            conn,
            date_filter=filters["date"],
            zone_filter=zone_code,
            event_filter=filters["event_name"],
            time_period=filters["time_period"],
        )
        aggregates = compute_aggregates(records)
    finally:
        conn.close()

    filters_label = _filters_description({**filters, "zone_code": zone_code})
    pdf_bytes = build_region_report_pdf(zone_info, records, aggregates, filters_label)
    fname = f"region_report_{zone_code}.pdf"
    return Response(
        pdf_bytes,
        mimetype="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{fname}"'},
    )


@crowd_bp.route("/admin-crowd-monitoring/report/daily/pdf")
def download_daily_pdf():
    auth = _require_admin()
    if auth is not None:
        return auth

    filters = _extract_filters()
    conn = _GET_DB_FN()
    try:
        records = query_filtered_analyses(
            conn,
            date_filter=filters["date"],
            building_filter=filters["building"],
            zone_filter=filters["zone_code"],
            event_filter=filters["event_name"],
            time_period=filters["time_period"],
        )
        aggregates = compute_aggregates(records)
    finally:
        conn.close()

    filters_label = _filters_description(filters)
    pdf_bytes = build_complete_day_pdf(records, aggregates, filters_label)
    date_tag = filters["date"] or "all_dates"
    fname = f"complete_day_crowd_report_{date_tag}.pdf"
    return Response(
        pdf_bytes,
        mimetype="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{fname}"'},
    )


@crowd_bp.route("/admin-crowd-monitoring/delete/<int:analysis_id>", methods=["POST"])
def delete_analysis(analysis_id: int):
    auth = _require_admin()
    if auth is not None:
        return auth

    conn = _GET_DB_FN()
    try:
        row = conn.execute(
            "SELECT heatmap_filename FROM crowd_analyses WHERE id = ?",
            (analysis_id,),
        ).fetchone()
        if row and row["heatmap_filename"]:
            hm_path = HEATMAPS_DIR / secure_filename(row["heatmap_filename"])
            if hm_path.exists():
                try:
                    os.remove(hm_path)
                except OSError:
                    pass
        conn.execute("DELETE FROM crowd_analyses WHERE id = ?", (analysis_id,))
        conn.commit()
    finally:
        conn.close()

    return redirect(url_for("crowd_dashboard", msg=f"Deleted analysis entry #{analysis_id}."))


@crowd_bp.route("/admin-crowd-monitoring/live/start", methods=["POST"])
def start_live_crowd():
    auth = _require_admin()
    if auth is not None:
        return auth

    source = request.form.get("camera_source", "0").strip() or "0"
    zone_code = request.form.get("zone_code", "G01").strip() or "G01"
    event_name = request.form.get("event_name", "").strip()

    conn = _GET_DB_FN()
    try:
        zrow = conn.execute(
            "SELECT * FROM crowd_zones WHERE zone_code = ? AND is_active = 1",
            (zone_code,),
        ).fetchone()
        if zrow is None:
            return redirect(url_for("crowd_dashboard", err="Please select a valid region for Live Camera."))
    finally:
        conn.close()

    ok, msg = LIVE_CAMERA.start_phase1_session(
        source_str=source,
        camera_id="CAM-01",
        zone_code=zone_code,
        session_name=event_name or f"Live Gate {datetime.now().strftime('%Y-%m-%d')}",
        min_hits=2,
        reg_threshold=0.36,
        low_threshold=0.26,
        save_snapshots=True,
    )
    if ok:
        return redirect(url_for("crowd_dashboard", msg=msg))
    return redirect(url_for("crowd_dashboard", err=msg))


@crowd_bp.route("/admin-crowd-monitoring/live/stop", methods=["POST"])
def stop_live_crowd():
    auth = _require_admin()
    if auth is not None:
        return auth

    saved = LIVE_CAMERA.stop_session(save_crowd=True)
    if saved:
        return redirect(
            url_for(
                "crowd_dashboard",
                date=saved["recorded_date"],
                msg=(
                    f"Saved high-quality heatmap & counts for {saved['zone_name']} ({saved['zone_code']}): "
                    f"{saved['people_detected']} unique people (Reg: {saved.get('unique_registered', 0)}, "
                    f"Unreg: {saved.get('unique_unregistered', 0)}), Peak {saved['max_crowd_count']} ({saved['crowd_level']})."
                ),
            )
        )
    return redirect(url_for("crowd_dashboard", msg="Live camera stopped."))


@crowd_bp.route("/admin-crowd-monitoring/live/status")
def live_crowd_status():
    if not session.get("admin_logged_in"):
        return jsonify({"error": "unauthorized"}), 401
    return jsonify(LIVE_CAMERA.get_status())


@crowd_bp.route("/admin-crowd-monitoring/live/feed")
def live_crowd_feed():
    auth = _require_admin()
    if auth is not None:
        return auth

    def generate():
        while True:
            frame_bytes = LIVE_CAMERA.get_latest_jpeg()
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
            )
            if not LIVE_CAMERA.is_running():
                break
            # Deliver the newest processed frame promptly; the camera worker owns pacing.
            time.sleep(0.06)

    return Response(generate(), mimetype="multipart/x-mixed-replace; boundary=frame")
