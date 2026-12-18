"""Analytics queries, overlap deduplication, and Matplotlib comparison graphs."""

import io
from collections import defaultdict
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from zones_seed import CAMPUS_ZONES

TIME_PERIODS = {
    "all": "All Day",
    "morning": "Morning (06:00 - 11:59)",
    "afternoon": "Afternoon (12:00 - 16:59)",
    "evening": "Evening (17:00 - 21:59)",
    "night": "Night (22:00 - 05:59)",
}

BUILDING_COMPARE_ORDER = [
    "Building 1 - Desh Department",
    "Building 2 - AIDS Building",
    "Building 3 - Central Library",
    "Building 4 - AIML Building",
]

GATE_CODES = ["G01", "G02", "G03", "G04", "G05", "G06"]
CANTEEN_CODES = ["C01", "C02", "C03", "C04", "C05"]

DENSITY_ORDER = {"Low": 1, "Moderate": 2, "High": 3, "Critical": 4, "Pending": 0}


def parse_timestamp(ts_str: Optional[str]) -> Optional[datetime]:
    """Parse ISO-like timestamp strings from recorded_at or analysed_at."""
    if not ts_str:
        return None
    clean = ts_str.strip().replace("T", " ")
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d"):
        try:
            return datetime.strptime(clean[:len(fmt) + 2].strip(), fmt)
        except ValueError:
            pass
    try:
        return datetime.fromisoformat(ts_str.strip())
    except ValueError:
        return None


def _matches_time_period(dt: Optional[datetime], period: str) -> bool:
    if not period or period == "all" or dt is None:
        return True
    hr = dt.hour
    if period == "morning":
        return 6 <= hr < 12
    if period == "afternoon":
        return 12 <= hr < 17
    if period == "evening":
        return 17 <= hr < 22
    if period == "night":
        return hr >= 22 or hr < 6
    return True


def _time_bucket_15m(dt: Optional[datetime]) -> str:
    if dt is None:
        return "unknown"
    bucket = (dt.minute // 15) * 15
    return f"{dt.strftime('%Y-%m-%d %H')}:{bucket:02d}"


def get_filter_options(connection) -> Dict[str, Any]:
    """Return available buildings, zones, dates, and events for filter dropdowns."""
    zones = [
        dict(r)
        for r in connection.execute(
            """
            SELECT zone_code, zone_name, parent_zone, category, low_light, seating_mixed, description
            FROM crowd_zones
            WHERE is_active = 1
            ORDER BY id
            """
        ).fetchall()
    ]
    buildings = []
    seen_b = set()
    for z in zones:
        b = z["parent_zone"] or "Other"
        if b not in seen_b:
            seen_b.add(b)
            buildings.append(b)

    rows = connection.execute(
        "SELECT recorded_at, analysed_at, event_name FROM crowd_analyses ORDER BY id DESC"
    ).fetchall()
    dates = sorted(
        {
            (r["recorded_at"] or r["analysed_at"] or "")[:10]
            for r in rows
            if (r["recorded_at"] or r["analysed_at"])
        },
        reverse=True,
    )
    events_from_analyses = {
        r["event_name"].strip() for r in rows if r["event_name"] and r["event_name"].strip()
    }
    events_from_table = {
        r["event_name"].strip()
        for r in connection.execute("SELECT event_name FROM events").fetchall()
        if r["event_name"] and r["event_name"].strip()
    }
    events = sorted(events_from_analyses | events_from_table)

    return {
        "zones": zones,
        "buildings": buildings,
        "dates": dates,
        "events": events,
        "time_periods": TIME_PERIODS,
    }


def query_filtered_analyses(
    connection,
    date_filter: str = "",
    building_filter: str = "",
    zone_filter: str = "",
    event_filter: str = "",
    time_period: str = "all",
) -> List[Dict[str, Any]]:
    """Fetch crowd analyses joined with zone metadata matching the requested filters."""
    sql = """
        SELECT
            a.*,
            COALESCE(z.zone_name, a.zone_code) AS zone_name,
            COALESCE(z.parent_zone, 'Other Campus Areas') AS parent_zone,
            COALESCE(z.category, 'other') AS category,
            COALESCE(z.low_light, 0) AS low_light,
            COALESCE(z.seating_mixed, 0) AS seating_mixed
        FROM crowd_analyses AS a
        LEFT JOIN crowd_zones AS z
            ON a.zone_code = z.zone_code
        WHERE 1=1
    """
    params: List[Any] = []
    if building_filter:
        sql += " AND z.parent_zone = ?"
        params.append(building_filter)
    if zone_filter:
        sql += " AND a.zone_code = ?"
        params.append(zone_filter)
    if event_filter:
        sql += " AND LOWER(COALESCE(a.event_name, '')) = LOWER(?)"
        params.append(event_filter.strip())

    sql += " ORDER BY COALESCE(NULLIF(a.recorded_at, ''), a.analysed_at) DESC, a.id DESC"
    raw_rows = [dict(r) for r in connection.execute(sql, params).fetchall()]

    filtered: List[Dict[str, Any]] = []
    for row in raw_rows:
        eff_ts = row.get("recorded_at") or row.get("analysed_at") or ""
        dt = parse_timestamp(eff_ts)
        row["effective_timestamp"] = eff_ts
        row["effective_date"] = eff_ts[:10] if eff_ts else ""
        row["effective_hour"] = dt.hour if dt else None

        if date_filter and row["effective_date"] != date_filter:
            continue
        if not _matches_time_period(dt, time_period):
            continue
        filtered.append(row)

    return filtered


def deduplicate_records(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Prevent double-counting across overlapping camera views for the same region/window.

    Returns both raw cross-video totals and deduplicated occupancy estimates.
    """
    if not records:
        return {
            "total_videos": 0,
            "raw_video_detections": 0,
            "raw_frame_detections": 0,
            "deduplicated_occupancy": 0,
            "max_observed_crowd": 0,
            "peak_location": "N/A",
            "peak_time": "N/A",
            "overall_density": "Low",
            "overlap_clusters_merged": 0,
            "moving_total": 0,
            "stationary_total": 0,
            "buckets": [],
        }

    buckets: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for row in records:
        dt = parse_timestamp(row.get("effective_timestamp"))
        t_bucket = _time_bucket_15m(dt)
        ov_group = (row.get("overlap_group") or "").strip().lower()
        if ov_group:
            key = (f"group:{ov_group}", t_bucket)
        elif row.get("is_overlapping_view"):
            key = (f"zone:{row['zone_code']}", t_bucket)
        else:
            key = (f"clip:{row['id']}", t_bucket)
        buckets[key].append(row)

    dedup_buckets = []
    dedup_occupancy = 0
    moving_total = 0
    stationary_total = 0
    overlap_clusters_merged = 0

    for key, group in buckets.items():
        if len(group) > 1:
            overlap_clusters_merged += 1
        peak_tracked = max(int(r.get("people_detected") or 0) for r in group)
        peak_frame = max(int(r.get("max_crowd_count") or 0) for r in group)
        rep = max(group, key=lambda r: int(r.get("max_crowd_count") or 0))
        dedup_occupancy += peak_tracked
        moving_total += max(int(r.get("moving_count") or 0) for r in group)
        stationary_total += max(int(r.get("stationary_count") or 0) for r in group)
        dedup_buckets.append(
            {
                "key": key,
                "zone_code": rep["zone_code"],
                "zone_name": rep["zone_name"],
                "parent_zone": rep["parent_zone"],
                "effective_hour": rep.get("effective_hour"),
                "effective_timestamp": rep.get("effective_timestamp"),
                "dedup_occupancy": peak_tracked,
                "max_crowd_count": peak_frame,
                "crowd_level": rep.get("crowd_level", "Low"),
                "clip_count": len(group),
            }
        )

    peak_row = max(records, key=lambda r: int(r.get("max_crowd_count") or 0))
    highest_density_row = max(
        records, key=lambda r: DENSITY_ORDER.get(r.get("crowd_level", "Low"), 0)
    )

    return {
        "total_videos": len(records),
        "raw_video_detections": sum(int(r.get("people_detected") or 0) for r in records),
        "raw_frame_detections": sum(int(r.get("raw_detections") or 0) for r in records),
        "deduplicated_occupancy": dedup_occupancy,
        "max_observed_crowd": int(peak_row.get("max_crowd_count") or 0),
        "peak_location": f"{peak_row['zone_name']} ({peak_row['zone_code']})",
        "peak_time": peak_row.get("effective_timestamp") or "N/A",
        "overall_density": highest_density_row.get("crowd_level", "Low"),
        "overlap_clusters_merged": overlap_clusters_merged,
        "moving_total": moving_total,
        "stationary_total": stationary_total,
        "buckets": dedup_buckets,
    }


def compute_aggregates(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute summary metrics and series data for all 6 comparison charts."""
    summary = deduplicate_records(records)
    buckets = summary["buckets"]

    # 1. Location-wise (by zone_code)
    zone_map: Dict[str, Dict[str, Any]] = {}
    for b in buckets:
        zc = b["zone_code"]
        if zc not in zone_map:
            zone_map[zc] = {
                "zone_code": zc,
                "zone_name": b["zone_name"],
                "parent_zone": b["parent_zone"],
                "dedup_occupancy": 0,
                "max_crowd_count": 0,
                "videos": 0,
                "crowd_level": "Low",
            }
        entry = zone_map[zc]
        entry["dedup_occupancy"] += b["dedup_occupancy"]
        entry["max_crowd_count"] = max(entry["max_crowd_count"], b["max_crowd_count"])
        entry["videos"] += b["clip_count"]
        if DENSITY_ORDER.get(b["crowd_level"], 0) > DENSITY_ORDER.get(entry["crowd_level"], 0):
            entry["crowd_level"] = b["crowd_level"]

    location_rows = sorted(
        zone_map.values(), key=lambda x: x["dedup_occupancy"], reverse=True
    )

    # 2. Hour-wise (0..23)
    hourly_dedup = [0] * 24
    hourly_peak = [0] * 24
    for b in buckets:
        hr = b.get("effective_hour")
        if hr is not None and 0 <= hr < 24:
            hourly_dedup[hr] += b["dedup_occupancy"]
            hourly_peak[hr] = max(hourly_peak[hr], b["max_crowd_count"])

    # 3. Peak crowd top zones
    peak_rows = sorted(
        zone_map.values(), key=lambda x: x["max_crowd_count"], reverse=True
    )[:10]

    # 4. Gate comparison
    zone_lookup = {z["zone_code"]: z["zone_name"] for z in CAMPUS_ZONES}
    gate_rows = []
    for gc in GATE_CODES:
        item = zone_map.get(gc, {})
        gate_rows.append(
            {
                "zone_code": gc,
                "zone_name": zone_lookup.get(gc, gc),
                "dedup_occupancy": item.get("dedup_occupancy", 0),
                "max_crowd_count": item.get("max_crowd_count", 0),
            }
        )

    # 5. Canteen comparison
    canteen_rows = []
    for cc in CANTEEN_CODES:
        item = zone_map.get(cc, {})
        canteen_rows.append(
            {
                "zone_code": cc,
                "zone_name": zone_lookup.get(cc, cc),
                "dedup_occupancy": item.get("dedup_occupancy", 0),
                "max_crowd_count": item.get("max_crowd_count", 0),
            }
        )

    # 6. Building comparison (Building 1, 2, 3, AIML Building)
    building_map = {
        b: {"building": b, "dedup_occupancy": 0, "max_crowd_count": 0}
        for b in BUILDING_COMPARE_ORDER
    }
    for b in buckets:
        pz = b["parent_zone"]
        if pz in building_map:
            building_map[pz]["dedup_occupancy"] += b["dedup_occupancy"]
            building_map[pz]["max_crowd_count"] = max(
                building_map[pz]["max_crowd_count"], b["max_crowd_count"]
            )
    building_rows = [building_map[b] for b in BUILDING_COMPARE_ORDER]

    return {
        "summary": summary,
        "location_rows": location_rows,
        "hourly_dedup": hourly_dedup,
        "hourly_peak": hourly_peak,
        "peak_rows": peak_rows,
        "gate_rows": gate_rows,
        "canteen_rows": canteen_rows,
        "building_rows": building_rows,
    }


def _empty_chart_png(title: str, message: str = "No crowd analysis data for selected filters.") -> bytes:
    fig, ax = plt.subplots(figsize=(6.4, 3.4), dpi=140)
    ax.text(0.5, 0.5, message, ha="center", va="center", fontsize=10, color="#64748b")
    ax.set_title(title, fontsize=11, fontweight="bold", color="#0b2545", pad=10)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_edgecolor("#e2e8f0")
    buf = io.BytesIO()
    fig.tight_layout()
    fig.savefig(buf, format="png", dpi=140)
    plt.close(fig)
    return buf.getvalue()


def render_chart_png(chart_name: str, aggregates: Dict[str, Any]) -> bytes:
    """Render one of the 6 comparison graphs as PNG bytes."""
    plt.rcParams.update({"axes.edgecolor": "#cbd5e1", "axes.linewidth": 0.8})

    if chart_name == "location_bar":
        rows = aggregates["location_rows"][:12]
        if not rows:
            return _empty_chart_png("Location-Wise Crowd Comparison")
        labels = [f"{r['zone_code']}\n{r['zone_name'][:16]}" for r in rows]
        dedup = [r["dedup_occupancy"] for r in rows]
        peaks = [r["max_crowd_count"] for r in rows]

        x = np.arange(len(labels))
        width = 0.38
        fig, ax = plt.subplots(figsize=(7.5, 3.8), dpi=140)
        ax.bar(x - width / 2, dedup, width, label="Deduplicated Occupancy", color="#1d4e89")
        ax.bar(x + width / 2, peaks, width, label="Max Crowd Peak", color="#f59e0b")
        ax.set_title("Location-Wise Crowd Comparison (Top Regions)", fontsize=11, fontweight="bold", color="#0b2545")
        ax.set_ylabel("People Count")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=7.5, rotation=22, ha="right")
        ax.legend(fontsize=8)
        ax.grid(axis="y", linestyle="--", alpha=0.4)

    elif chart_name == "hourly_line":
        dedup = aggregates["hourly_dedup"]
        peaks = aggregates["hourly_peak"]
        if sum(dedup) == 0 and sum(peaks) == 0:
            return _empty_chart_png("Hour-Wise Crowd Trend")
        hours = list(range(24))
        fig, ax = plt.subplots(figsize=(10.8, 4.3), dpi=150)
        fig.patch.set_facecolor("#ffffff")
        ax.set_facecolor("#ffffff")
        ax.plot(hours, dedup, marker="o", markersize=5, linewidth=2.8,
                color="#2164e8", label="Crowd count", zorder=3)
        ax.fill_between(hours, dedup, alpha=0.12, color="#2164e8", zorder=2)
        ax.plot(hours, peaks, linewidth=1.4, linestyle="--", color="#94a3b8",
                alpha=0.85, label="Peak frame count", zorder=1)
        peak_hour = max(range(24), key=lambda h: dedup[h])
        ax.scatter([peak_hour], [dedup[peak_hour]], s=90, color="#e53935",
                   edgecolor="white", linewidth=1.5, zorder=4)
        ax.annotate(f"Peak: {dedup[peak_hour]:,}", (peak_hour, dedup[peak_hour]),
                    xytext=(8, 12), textcoords="offset points", fontsize=9,
                    fontweight="bold", color="#172b4d",
                    bbox={"boxstyle": "round,pad=0.35", "fc": "white", "ec": "#cbd5e1"})
        ax.set_title("Crowd Count Over Time", fontsize=15, fontweight="bold", color="#102a43", pad=16)
        ax.set_xlabel("Time of day", color="#334155", labelpad=8)
        ax.set_ylabel("Crowd count", color="#334155")
        ax.set_xticks(range(0, 24, 3))
        ax.set_xticklabels([f"{h % 12 or 12} {'AM' if h < 12 else 'PM'}" for h in range(0, 24, 3)])
        ax.tick_params(colors="#475569", labelsize=9)
        ax.grid(True, axis="both", color="#dbe4ef", linewidth=0.8, alpha=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#94a3b8")
        ax.legend(frameon=False, fontsize=9, loc="upper left")
        fig.tight_layout()

    elif chart_name == "peak_crowd":
        rows = aggregates["peak_rows"][:10]
        if not rows or all(r["max_crowd_count"] == 0 for r in rows):
            return _empty_chart_png("Peak Crowd Hotspots")
        labels = [f"{r['zone_name'][:22]} ({r['zone_code']})" for r in reversed(rows)]
        values = [r["max_crowd_count"] for r in reversed(rows)]
        colors = [
            "#dc2626" if r["crowd_level"] == "Critical"
            else "#ea580c" if r["crowd_level"] == "High"
            else "#2563eb" if r["crowd_level"] == "Moderate"
            else "#16a34a"
            for r in reversed(rows)
        ]
        fig, ax = plt.subplots(figsize=(7.2, 3.6), dpi=140)
        bars = ax.barh(labels, values, color=colors)
        ax.bar_label(bars, padding=3, fontsize=8)
        ax.set_title("Peak Crowd Count by Location", fontsize=11, fontweight="bold", color="#0b2545")
        ax.set_xlabel("Max Observed Crowd Count")
        ax.tick_params(axis="y", labelsize=8)
        ax.grid(axis="x", linestyle="--", alpha=0.4)

    elif chart_name == "gate_comparison":
        rows = aggregates["gate_rows"]
        if all(r["dedup_occupancy"] == 0 and r["max_crowd_count"] == 0 for r in rows):
            return _empty_chart_png("Gate Comparison (Main vs Secondary)")
        labels = [f"{r['zone_code']}\n{r['zone_name'][:15]}" for r in rows]
        dedup = [r["dedup_occupancy"] for r in rows]
        peaks = [r["max_crowd_count"] for r in rows]
        x = np.arange(len(labels))
        width = 0.36
        fig, ax = plt.subplots(figsize=(6.8, 3.5), dpi=140)
        ax.bar(x - width / 2, dedup, width, label="Deduplicated Occupancy", color="#0f766e")
        ax.bar(x + width / 2, peaks, width, label="Peak Count", color="#f59e0b")
        ax.set_title("Gate Comparison (Main vs Secondary Gates)", fontsize=11, fontweight="bold", color="#0b2545")
        ax.set_ylabel("People Count")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=7.5)
        ax.legend(fontsize=8)
        ax.grid(axis="y", linestyle="--", alpha=0.4)

    elif chart_name == "canteen_comparison":
        rows = aggregates["canteen_rows"]
        if all(r["dedup_occupancy"] == 0 and r["max_crowd_count"] == 0 for r in rows):
            return _empty_chart_png("Canteen Comparison (All 5 Canteens)")
        labels = [f"{r['zone_code']}\n{r['zone_name'][:15]}" for r in rows]
        dedup = [r["dedup_occupancy"] for r in rows]
        peaks = [r["max_crowd_count"] for r in rows]
        x = np.arange(len(labels))
        width = 0.36
        fig, ax = plt.subplots(figsize=(6.8, 3.5), dpi=140)
        ax.bar(x - width / 2, dedup, width, label="Deduplicated Occupancy", color="#7c3aed")
        ax.bar(x + width / 2, peaks, width, label="Peak Count", color="#fb923c")
        ax.set_title("Canteen Comparison (All 5 Campus Canteens)", fontsize=11, fontweight="bold", color="#0b2545")
        ax.set_ylabel("People Count")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8)
        ax.legend(fontsize=8)
        ax.grid(axis="y", linestyle="--", alpha=0.4)

    elif chart_name == "building_comparison":
        rows = aggregates["building_rows"]
        if all(r["dedup_occupancy"] == 0 and r["max_crowd_count"] == 0 for r in rows):
            return _empty_chart_png("Building Comparison (B1, B2, B3 & AIML)")
        short_names = [
            "B1: Desh",
            "B2: AIDS",
            "B3: Central Lib",
            "B4: AIML",
        ]
        dedup = [r["dedup_occupancy"] for r in rows]
        peaks = [r["max_crowd_count"] for r in rows]
        x = np.arange(len(short_names))
        width = 0.36
        fig, ax = plt.subplots(figsize=(6.8, 3.5), dpi=140)
        ax.bar(x - width / 2, dedup, width, label="Deduplicated Occupancy", color="#1d4e89")
        ax.bar(x + width / 2, peaks, width, label="Peak Count", color="#ef4444")
        ax.set_title("Building Comparison (Building 1, 2, 3 & AIML)", fontsize=11, fontweight="bold", color="#0b2545")
        ax.set_ylabel("People Count")
        ax.set_xticks(x)
        ax.set_xticklabels(short_names, fontsize=8.5)
        ax.legend(fontsize=8)
        ax.grid(axis="y", linestyle="--", alpha=0.4)

    else:
        return _empty_chart_png("Unknown Chart")

    buf = io.BytesIO()
    fig.tight_layout()
    fig.savefig(buf, format="png", dpi=140)
    plt.close(fig)
    return buf.getvalue()
