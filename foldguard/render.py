"""Report renderers (`table`, `json`, `md`, `html`) for FoldGuard."""

from __future__ import annotations

import html
import json
from typing import Sequence

from foldguard.models import Report

SUPPORTED_FORMATS = ("table", "json", "md", "html")


def _ascii_table(headers: Sequence[str], rows: Sequence[Sequence[str]], max_width: int = 64) -> str:
    """Render a clean pure-ASCII table safe for Windows PowerShell/cmd.exe (cp1252)."""
    clipped: list[list[str]] = []
    widths = [len(h) for h in headers]
    for row in rows:
        c_row: list[str] = []
        for idx, cell in enumerate(row):
            s = str(cell).replace("\n", " ")
            if len(s) > max_width:
                s = s[: max_width - 3] + "..."
            c_row.append(s)
            widths[idx] = max(widths[idx], len(s))
        clipped.append(c_row)

    sep = "+" + "+".join("-" * (w + 2) for w in widths) + "+"
    header_line = "|" + "|".join(f" {h.ljust(w)} " for h, w in zip(headers, widths)) + "|"
    lines = [sep, header_line, sep]
    for row in clipped:
        lines.append("|" + "|".join(f" {c.ljust(w)} " for c, w in zip(row, widths)) + "|")
    lines.append(sep)
    return "\n".join(lines)


def render_table(report: Report) -> str:
    """Render Report as a crisp ASCII terminal table."""
    report.finalize()
    lines = [
        f"FoldGuard {report.command.upper()} | Status: {report.status} | Mode: {report.detected_mode}",
        f"Target : {report.target}",
        (
            f"Summary: {report.summary['errors']} error(s), "
            f"{report.summary['warnings']} warning(s), {report.summary['info']} info"
        ),
    ]

    if report.metrics:
        lines.append("")
        lines.append("Metrics:")
        m_rows = [
            [
                m.name,
                str(m.value_a),
                str(m.value_b),
                str(m.delta),
                str(m.threshold),
                "PASS" if m.passed else "FAIL",
            ]
            for m in report.metrics
        ]
        lines.append(
            _ascii_table(
                ["Metric", "Run A", "Run B", "Delta", "Threshold", "Check"],
                m_rows,
                max_width=32,
            )
        )

    if report.findings:
        lines.append("")
        lines.append("Findings:")
        f_rows = [
            [f.rule_id, f.severity.value, f.location, f.message, f.fix_hint]
            for f in report.findings
        ]
        lines.append(
            _ascii_table(
                ["Rule ID", "Severity", "Location", "Message", "Fix Hint"],
                f_rows,
                max_width=56,
            )
        )
        seen_urls: dict[str, str] = {}
        for f in report.findings:
            seen_urls[f.rule_id] = f.evidence_url
        lines.append("")
        lines.append("Evidence References:")
        for rid, url in seen_urls.items():
            lines.append(f"  - {rid}: {url}")
    else:
        lines.append("")
        lines.append("No issues found.")

    return "\n".join(lines)


def render_json(report: Report) -> str:
    """Render Report as deterministic indented JSON."""
    return json.dumps(report.to_dict(), indent=2)


def _md_escape(text: object) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def render_markdown(report: Report) -> str:
    """Render Report as GitHub-Flavored Markdown."""
    report.finalize()
    lines = [
        f"# FoldGuard `{report.command}` Report - **{report.status}**",
        "",
        f"- **Target:** `{report.target}`",
        f"- **Detected Mode:** `{report.detected_mode}`",
        (
            f"- **Summary:** {report.summary['errors']} error(s), "
            f"{report.summary['warnings']} warning(s), {report.summary['info']} info"
        ),
    ]

    if report.metrics:
        lines.extend(
            [
                "",
                "## Metrics",
                "",
                "| Metric | Run A | Run B | Delta | Threshold | Check |",
                "| --- | --- | --- | --- | --- | --- |",
            ]
        )
        for m in report.metrics:
            chk = "PASS" if m.passed else "FAIL"
            lines.append(
                f"| `{_md_escape(m.name)}` | {_md_escape(m.value_a)} | {_md_escape(m.value_b)} "
                f"| {_md_escape(m.delta)} | {_md_escape(m.threshold)} | **{chk}** |"
            )

    if report.findings:
        lines.extend(
            [
                "",
                "## Findings",
                "",
                "| Rule ID | Severity | Location | Message | Evidence | Fix Hint |",
                "| --- | --- | --- | --- | --- | --- |",
            ]
        )
        for f in report.findings:
            lines.append(
                f"| `{_md_escape(f.rule_id)}` | **{f.severity.value}** | `{_md_escape(f.location)}` "
                f"| {_md_escape(f.message)} | {_md_escape(f.evidence_url)} | {_md_escape(f.fix_hint)} |"
            )
    else:
        lines.extend(["", "No issues found."])

    return "\n".join(lines)


def render_html(report: Report) -> str:
    """Render Report as a standalone, offline-viewable HTML5 document."""
    report.finalize()
    badge_color = {"PASS": "#16a34a", "WARN": "#d97706", "FAIL": "#dc2626"}.get(
        report.status, "#4b5563"
    )
    esc = html.escape

    metric_section = ""
    if report.metrics:
        rows_html = []
        for m in report.metrics:
            cls = "pass" if m.passed else "fail"
            rows_html.append(
                f"<tr><td><code>{esc(m.name)}</code></td>"
                f"<td>{esc(str(m.value_a))}</td><td>{esc(str(m.value_b))}</td>"
                f"<td>{esc(str(m.delta))}</td><td>{esc(str(m.threshold))}</td>"
                f"<td class='{cls}'>{'PASS' if m.passed else 'FAIL'}</td></tr>"
            )
        metric_section = (
            "<h2>Metrics</h2><table><thead><tr>"
            "<th>Metric</th><th>Run A</th><th>Run B</th><th>Delta</th><th>Threshold</th><th>Check</th>"
            "</tr></thead><tbody>" + "".join(rows_html) + "</tbody></table>"
        )

    if report.findings:
        f_rows = []
        for f in report.findings:
            sev_cls = f.severity.value.lower()
            f_rows.append(
                f"<tr><td><code>{esc(f.rule_id)}</code></td>"
                f"<td class='{sev_cls}'>{esc(f.severity.value)}</td>"
                f"<td><code>{esc(f.location)}</code></td>"
                f"<td>{esc(f.message)}</td>"
                f"<td>{esc(f.evidence_url)}</td>"
                f"<td>{esc(f.fix_hint)}</td></tr>"
            )
        findings_section = (
            "<h2>Findings</h2><table><thead><tr>"
            "<th>Rule ID</th><th>Severity</th><th>Location</th><th>Message</th>"
            "<th>Evidence</th><th>Fix Hint</th>"
            "</tr></thead><tbody>" + "".join(f_rows) + "</tbody></table>"
        )
    else:
        findings_section = "<p>No issues found.</p>"

    return (
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
        f"<title>FoldGuard {esc(report.command)} Report</title>"
        "<style>"
        "body{font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;margin:2rem;color:#111827;}"
        ".badge{display:inline-block;padding:0.2rem 0.6rem;border-radius:4px;color:#fff;font-weight:600;}"
        "table{border-collapse:collapse;width:100%;margin-top:0.75rem;font-size:0.9rem;}"
        "th,td{border:1px solid #d1d5db;padding:0.5rem;text-align:left;vertical-align:top;}"
        "th{background:#f3f4f6;} .error,.fail{color:#dc2626;font-weight:600;}"
        ".warn{color:#d97706;font-weight:600;} .pass{color:#16a34a;font-weight:600;}"
        "code{background:#f3f4f6;padding:0.1rem 0.25rem;border-radius:3px;}"
        "</style></head><body>"
        f"<h1>FoldGuard <code>{esc(report.command)}</code> Report "
        f"<span class='badge' style='background:{badge_color}'>{esc(report.status)}</span></h1>"
        f"<p><strong>Target:</strong> <code>{esc(report.target)}</code> | "
        f"<strong>Mode:</strong> <code>{esc(report.detected_mode)}</code> | "
        f"<strong>Summary:</strong> {report.summary['errors']} error(s), "
        f"{report.summary['warnings']} warning(s), {report.summary['info']} info</p>"
        f"{metric_section}{findings_section}"
        "</body></html>"
    )


def render_report(report: Report, fmt: str) -> str:
    """Dispatch report rendering by format name."""
    if fmt == "table":
        return render_table(report)
    if fmt == "json":
        return render_json(report)
    if fmt == "md":
        return render_markdown(report)
    if fmt == "html":
        return render_html(report)
    raise ValueError(f"Unsupported format: {fmt}")
