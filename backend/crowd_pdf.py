"""ReportLab PDF generator for Individual Video, Region, and Complete Day reports."""

import io
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image as RLImage,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from crowd_analytics import render_chart_png
from yolo_processor import HEATMAPS_DIR

NAVY = colors.HexColor("#0b2545")
BLUE = colors.HexColor("#1d4e89")
LIGHT_BG = colors.HexColor("#f1f5f9")
BORDER = colors.HexColor("#cbd5e1")
TEXT_DARK = colors.HexColor("#0f172a")
TEXT_MUTED = colors.HexColor("#475569")


def _styles():
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "ReportTitle",
            parent=base["Title"],
            fontSize=19,
            leading=23,
            textColor=NAVY,
            spaceAfter=4,
            alignment=0,
        ),
        "subtitle": ParagraphStyle(
            "ReportSub",
            parent=base["Normal"],
            fontSize=10,
            leading=14,
            textColor=TEXT_MUTED,
            spaceAfter=12,
        ),
        "h2": ParagraphStyle(
            "SectionH2",
            parent=base["Heading2"],
            fontSize=13,
            leading=17,
            textColor=BLUE,
            spaceBefore=12,
            spaceAfter=6,
        ),
        "body": ParagraphStyle(
            "BodyTextClean",
            parent=base["Normal"],
            fontSize=9.5,
            leading=14,
            textColor=TEXT_DARK,
            spaceAfter=6,
        ),
        "note": ParagraphStyle(
            "NoteStyle",
            parent=base["Normal"],
            fontSize=8.5,
            leading=12,
            textColor=TEXT_MUTED,
            backColor=LIGHT_BG,
            borderPadding=6,
            spaceAfter=8,
        ),
    }


def _kv_table(rows: List[List[Any]], col_widths=None) -> Table:
    tbl = Table(rows, colWidths=col_widths or [2.3 * inch, 4.4 * inch])
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), LIGHT_BG),
                ("TEXTCOLOR", (0, 0), (-1, -1), TEXT_DARK),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTNAME", (1, 0), (1, -1), "Helvetica"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("GRID", (0, 0), (-1, -1), 0.5, BORDER),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ("LEFTPADDING", (0, 0), (-1, -1), 7),
                ("RIGHTPADDING", (0, 0), (-1, -1), 7),
            ]
        )
    )
    return tbl


def _data_table(headers: List[str], data_rows: List[List[Any]], col_widths=None) -> Table:
    all_rows = [headers] + data_rows
    tbl = Table(all_rows, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, 0), 8.5),
                ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
                ("FONTSIZE", (0, 1), (-1, -1), 8),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
                ("GRID", (0, 0), (-1, -1), 0.5, BORDER),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    return tbl


def _embed_heatmap(filename: str, max_width: float = 6.2 * inch, max_height: float = 3.2 * inch):
    if not filename:
        return None
    path = HEATMAPS_DIR / filename
    if not path.exists():
        return None
    img = RLImage(str(path))
    iw, ih = img.imageWidth, img.imageHeight
    if iw <= 0 or ih <= 0:
        return None
    scale = min(max_width / iw, max_height / ih)
    img.drawWidth = iw * scale
    img.drawHeight = ih * scale
    return img


def _embed_png_bytes(png_bytes: bytes, max_width: float = 6.4 * inch, max_height: float = 3.1 * inch):
    buf = io.BytesIO(png_bytes)
    img = RLImage(buf)
    iw, ih = img.imageWidth, img.imageHeight
    if iw <= 0 or ih <= 0:
        return None
    scale = min(max_width / iw, max_height / ih)
    img.drawWidth = iw * scale
    img.drawHeight = ih * scale
    return img


def _privacy_footer(st) -> Paragraph:
    return Paragraph(
        "<b>Data-Handling Compliance:</b> Original uploaded video files are deleted immediately "
        "after YOLO processing. Only anonymised crowd counts, timestamps, region IDs, "
        "spatial heatmaps, and analytical reports are retained.",
        st["note"],
    )


def build_individual_video_pdf(record: Dict[str, Any]) -> bytes:
    """Level 1: Individual Video Report PDF."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf, pagesize=A4, leftMargin=40, rightMargin=40, topMargin=40, bottomMargin=40
    )
    st = _styles()
    story: List[Any] = []

    story.append(Paragraph("VIT AI Crowd Monitoring — Individual Video Report", st["title"]))
    story.append(
        Paragraph(
            f"Generated on {datetime.now().strftime('%Y-%m-%d %H:%M')} | Analysis ID #{record['id']}",
            st["subtitle"],
        )
    )
    story.append(_privacy_footer(st))

    story.append(Paragraph("1. Selected Region & Video Details", st["h2"]))
    story.append(
        _kv_table(
            [
                ["Selected Region", f"{record['zone_name']} ({record['zone_code']})"],
                ["Campus Building / Area", record.get("parent_zone") or "N/A"],
                ["Event Name", record.get("event_name") or "General Monitoring"],
                ["Recording Date & Time", record.get("recorded_at") or "Not provided"],
                ["Analysed At", record.get("analysed_at") or "N/A"],
                ["Original Video Label", f"{record['video_label']} (Deleted after processing)"],
                [
                    "Overlapping View Tag",
                    record.get("overlap_group")
                    or ("Marked as overlapping view" if record.get("is_overlapping_view") else "Independent view"),
                ],
            ]
        )
    )

    story.append(Paragraph("2. Crowd Detection & Movement Analysis", st["h2"]))
    story.append(
        _kv_table(
            [
                ["Total People Detected (Tracked in Video)", str(record.get("people_detected") or 0)],
                ["Raw Frame Detections (All Sampled Frames)", str(record.get("raw_detections") or 0)],
                ["Maximum Observed Crowd Count", f"{record.get('max_crowd_count') or 0} (at {record.get('peak_timestamp_sec') or 0:.1f}s)"],
                ["Average Crowd Per Frame", f"{record.get('avg_crowd_count') or 0:.1f}"],
                ["Crowd Density Classification", str(record.get("crowd_level") or "Low")],
                ["Average YOLO Confidence", f"{record.get('confidence') or 0:.1f}%"],
                ["Movement Analysis", record.get("movement_summary") or "N/A"],
                ["Congestion Hotspots", record.get("congestion_areas") or "N/A"],
            ]
        )
    )

    story.append(Paragraph("3. Spatial Heatmap & Congestion Areas", st["h2"]))
    hm = _embed_heatmap(record.get("heatmap_filename") or "")
    if hm:
        story.append(hm)
    else:
        story.append(Paragraph("No heatmap image available for this entry.", st["body"]))

    story.append(Paragraph("4. AI-Generated Safety Recommendations", st["h2"]))
    story.append(Paragraph(record.get("recommendations") or "Standard monitoring advised.", st["body"]))

    doc.build(story)
    return buf.getvalue()


def build_region_report_pdf(
    zone_info: Dict[str, Any],
    records: List[Dict[str, Any]],
    aggregates: Dict[str, Any],
    filters_label: str,
) -> bytes:
    """Level 2: Combined Region Report PDF."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf, pagesize=A4, leftMargin=40, rightMargin=40, topMargin=40, bottomMargin=40
    )
    st = _styles()
    summary = aggregates["summary"]
    story: List[Any] = []

    story.append(
        Paragraph(
            f"VIT AI Crowd Monitoring — Region Report: {zone_info['zone_name']} ({zone_info['zone_code']})",
            st["title"],
        )
    )
    story.append(
        Paragraph(
            f"Building/Area: {zone_info.get('parent_zone', 'Campus')} | Filters: {filters_label} | Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
            st["subtitle"],
        )
    )
    story.append(_privacy_footer(st))

    story.append(Paragraph("1. Region Summary & Deduplication Metrics", st["h2"]))
    story.append(
        _kv_table(
            [
                ["Region & Zone Code", f"{zone_info['zone_name']} ({zone_info['zone_code']})"],
                ["Campus Building / Area", zone_info.get("parent_zone") or "N/A"],
                ["Videos Analysed", str(summary["total_videos"])],
                [
                    "Estimated Deduplicated Occupancy",
                    f"{summary['deduplicated_occupancy']} (overlap clusters merged: {summary['overlap_clusters_merged']})",
                ],
                [
                    "Raw Detections Across Videos (Non-Unique)",
                    f"{summary['raw_video_detections']} tracked across clips / {summary['raw_frame_detections']} frame hits",
                ],
                [
                    "Maximum Observed Crowd Count",
                    f"{summary['max_observed_crowd']} (at {summary['peak_time']})",
                ],
                ["Highest Crowd Density Classification", summary["overall_density"]],
                [
                    "Movement Breakdown",
                    f"{summary['moving_total']} moving vs {summary['stationary_total']} stationary/seated",
                ],
            ]
        )
    )
    story.append(
        Paragraph(
            "<b>Note on Unique vs. Cross-Video Detections:</b> When multiple videos cover overlapping "
            "views of the same region and time window, counts are deduplicated using peak overlap "
            "windowing rather than summed directly as unique visitors.",
            st["note"],
        )
    )

    story.append(Paragraph("2. Video Analyses Breakdown", st["h2"]))
    if records:
        table_rows = []
        for r in records:
            table_rows.append(
                [
                    Paragraph(str(r["video_label"]), st["body"]),
                    str(r.get("event_name") or "-"),
                    str(r.get("effective_timestamp") or "-"),
                    str(r.get("people_detected") or 0),
                    str(r.get("max_crowd_count") or 0),
                    str(r.get("crowd_level") or "-"),
                    Paragraph(str(r.get("congestion_areas") or "-"), st["body"]),
                ]
            )
        story.append(
            _data_table(
                ["Video", "Event", "Time", "Detected", "Peak", "Density", "Congestion Areas"],
                table_rows,
                col_widths=[1.05 * inch, 0.9 * inch, 1.05 * inch, 0.65 * inch, 0.55 * inch, 0.7 * inch, 1.8 * inch],
            )
        )
    else:
        story.append(Paragraph("No video analyses recorded for this region under the selected filters.", st["body"]))

    # Embed up to 2 most recent / highest peak heatmaps
    top_heatmaps = sorted(records, key=lambda r: int(r.get("max_crowd_count") or 0), reverse=True)[:2]
    if any(r.get("heatmap_filename") for r in top_heatmaps):
        story.append(Paragraph("3. Spatial Heatmaps (Highest Peak Clips)", st["h2"]))
        for r in top_heatmaps:
            hm = _embed_heatmap(r.get("heatmap_filename") or "", max_height=2.6 * inch)
            if hm:
                story.append(
                    Paragraph(
                        f"<b>{r['video_label']}</b> — Peak {r.get('max_crowd_count', 0)} ({r.get('crowd_level', 'Low')}) | {r.get('congestion_areas', '')}",
                        st["body"],
                    )
                )
                story.append(hm)
                story.append(Spacer(1, 8))

    story.append(Paragraph("4. AI Safety Recommendations", st["h2"]))
    unique_recs = []
    for r in records:
        rec = (r.get("recommendations") or "").strip()
        if rec and rec not in unique_recs:
            unique_recs.append(rec)
    if unique_recs:
        for rec in unique_recs[:4]:
            story.append(Paragraph(f"• {rec}", st["body"]))
    else:
        story.append(Paragraph("No specific safety alerts generated yet for this region.", st["body"]))

    doc.build(story)
    return buf.getvalue()


def build_complete_day_pdf(
    records: List[Dict[str, Any]],
    aggregates: Dict[str, Any],
    filters_label: str,
) -> bytes:
    """Level 3: Complete Day Consolidated Campus PDF Report with all 6 comparison graphs."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf, pagesize=A4, leftMargin=36, rightMargin=36, topMargin=38, bottomMargin=38
    )
    st = _styles()
    summary = aggregates["summary"]
    story: List[Any] = []

    story.append(Paragraph("VIT AI Crowd Monitoring — Complete Day Consolidated Report", st["title"]))
    story.append(
        Paragraph(
            f"Scope: {filters_label} | Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
            st["subtitle"],
        )
    )
    story.append(_privacy_footer(st))

    story.append(Paragraph("1. Executive Daily Crowd Summary", st["h2"]))
    story.append(
        _kv_table(
            [
                ["Videos Analysed", str(summary["total_videos"])],
                [
                    "Estimated Deduplicated Occupancy (Non-Double-Counted)",
                    f"{summary['deduplicated_occupancy']} (overlap clusters merged: {summary['overlap_clusters_merged']})",
                ],
                [
                    "Total Detections Across Videos (Non-Unique Sum)",
                    f"{summary['raw_video_detections']} clip detections / {summary['raw_frame_detections']} frame hits",
                ],
                [
                    "Peak Crowd Location & Count",
                    f"{summary['peak_location']} — Max {summary['max_observed_crowd']} people",
                ],
                ["Peak Crowd Time", str(summary["peak_time"])],
                ["Peak Crowd Density Classification", summary["overall_density"]],
                [
                    "Movement vs. Stationary Split",
                    f"{summary['moving_total']} moving | {summary['stationary_total']} stationary/seated",
                ],
            ]
        )
    )
    story.append(
        Paragraph(
            "<b>Technical Distinction (Unique vs. Cross-Video Detections):</b> People appearing in "
            "multiple videos or overlapping camera angles cannot be summed directly as unique campus visitors. "
            "This report tracks both raw detections across videos and deduplicated occupancy using overlap-group "
            "and time-window peak merging.",
            st["note"],
        )
    )

    story.append(Paragraph("2. Location-Wise Crowd & Density Summary", st["h2"]))
    loc_rows = aggregates["location_rows"]
    if loc_rows:
        tbl_data = [
            [
                f"{r['zone_code']}",
                Paragraph(r["zone_name"], st["body"]),
                Paragraph(r["parent_zone"], st["body"]),
                str(r["videos"]),
                str(r["dedup_occupancy"]),
                str(r["max_crowd_count"]),
                r["crowd_level"],
            ]
            for r in loc_rows
        ]
        story.append(
            _data_table(
                ["Code", "Region Name", "Building / Area", "Clips", "Dedup Occ.", "Max Peak", "Density"],
                tbl_data,
                col_widths=[0.55 * inch, 1.65 * inch, 1.45 * inch, 0.45 * inch, 0.75 * inch, 0.65 * inch, 0.75 * inch],
            )
        )
    else:
        story.append(Paragraph("No crowd analyses matched the selected filters.", st["body"]))

    story.append(PageBreak())
    story.append(Paragraph("3. Daily Crowd Comparison Graphs", st["h2"]))
    chart_specs = [
        ("location_bar", "Location-Wise Comparison"),
        ("hourly_line", "Hour-Wise Crowd Trend"),
        ("peak_crowd", "Peak Crowd Hotspots"),
        ("gate_comparison", "Gate Comparison (Main vs Secondary)"),
        ("canteen_comparison", "Canteen Comparison (All 5 Canteens)"),
        ("building_comparison", "Building Comparison (B1, B2, B3 & AIML)"),
    ]
    for idx, (chart_key, caption) in enumerate(chart_specs):
        png = render_chart_png(chart_key, aggregates)
        img = _embed_png_bytes(png, max_width=6.4 * inch, max_height=2.95 * inch)
        if img:
            story.append(Paragraph(f"<b>{caption}</b>", st["body"]))
            story.append(img)
            story.append(Spacer(1, 6))
        if idx in (1, 3):
            story.append(PageBreak())

    # Top Heatmaps & Hotspots
    top_clips = sorted(records, key=lambda r: int(r.get("max_crowd_count") or 0), reverse=True)[:3]
    if any(r.get("heatmap_filename") for r in top_clips):
        story.append(PageBreak())
        story.append(Paragraph("4. Key Congestion Heatmaps & Hotspots", st["h2"]))
        for r in top_clips:
            hm = _embed_heatmap(r.get("heatmap_filename") or "", max_height=2.4 * inch)
            if hm:
                story.append(
                    Paragraph(
                        f"<b>{r['zone_name']} ({r['zone_code']})</b> — {r['video_label']} | Peak: {r.get('max_crowd_count', 0)} ({r.get('crowd_level', 'Low')}) | {r.get('congestion_areas', '')}",
                        st["body"],
                    )
                )
                story.append(hm)
                story.append(Spacer(1, 8))

    story.append(Paragraph("5. Consolidated AI Safety Recommendations", st["h2"]))
    seen_recs = []
    for r in sorted(records, key=lambda x: int(x.get("max_crowd_count") or 0), reverse=True):
        rec = (r.get("recommendations") or "").strip()
        label = f"<b>[{r['zone_code']} - {r['zone_name']}]</b> {rec}"
        if rec and label not in seen_recs:
            seen_recs.append(label)
    if seen_recs:
        for item in seen_recs[:8]:
            story.append(Paragraph(f"• {item}", st["body"]))
    else:
        story.append(Paragraph("No safety alerts recorded for this period.", st["body"]))

    doc.build(story)
    return buf.getvalue()
