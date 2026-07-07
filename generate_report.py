# generate_report.py
# Reads the latest pipeline run JSON and generates
# a clean Markdown + HTML report.
#
# Usage:
#   python generate_report.py
#   python generate_report.py --file reports/run_20260705_212703.json

import json
import os
import argparse
from datetime import datetime


def load_latest_report(reports_dir: str = "reports") -> tuple[dict, str]:
    """
    Load the most recent pipeline run JSON file.
    Returns (report_dict, filepath).
    """
    files = [
        f for f in os.listdir(reports_dir)
        if f.startswith("run_") and f.endswith(".json")
    ]
    if not files:
        raise FileNotFoundError(f"No run_*.json files found in {reports_dir}/")

    # Sort by filename — timestamps are embedded so lexicographic = chronological
    latest = sorted(files)[-1]
    filepath = os.path.join(reports_dir, latest)

    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)

    return data, filepath


def load_specific_report(filepath: str) -> dict:
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)


# ─────────────────────────────────────────────────────────────
# Markdown generator
# ─────────────────────────────────────────────────────────────

def generate_markdown(data: dict) -> str:
    """
    Convert a pipeline run JSON into a clean Markdown report.

    Structure:
      1. Header — project name, timestamp, duration
      2. Executive summary — reviewer verdict
      3. Execution plan
      4. Requirements
      5. Architecture
      6. Database schema
      7. API design
      8. Review findings
      9. Performance metrics
    """
    state = data.get("pipeline_state", {})
    project_idea = data.get("project_idea", "Unknown project")
    timestamp = data.get("run_timestamp", "")
    duration = data.get("total_duration_seconds", 0)

    lines = []

    # ── Header ────────────────────────────────────────────────
    lines += [
        "# CodeForge AI — Project Blueprint",
        "",
        f"**Project:** {project_idea[:100]}",
        f"**Generated:** {timestamp[:19].replace('T', ' ')}",
        f"**Pipeline duration:** {duration:.1f}s",
        f"**Model:** llama-3.3-70b-versatile via Groq",
        "",
        "---",
        "",
    ]

    # ── Executive summary from Reviewer ───────────────────────
    review = state.get("review_report")
    if review:
        quality     = review.get("overall_quality", "unknown")
        score       = review.get("consistency_score", 0)
        approved    = review.get("approved_for_implementation", False)
        criticals   = review.get("critical_issues_count", 0)
        summary_txt = review.get("summary", "")

        status_emoji = "✅" if approved else "⚠️"

        lines += [
            "## Executive Summary",
            "",
            f"| Metric | Value |",
            f"|--------|-------|",
            f"| Overall Quality | **{quality.upper()}** |",
            f"| Consistency Score | **{score:.2f} / 1.0** |",
            f"| Critical Issues | **{criticals}** |",
            f"| Approved for Implementation | **{status_emoji} {'YES' if approved else 'NO'}** |",
            "",
            f"> {summary_txt}",
            "",
            "---",
            "",
        ]

    # ── Execution plan ─────────────────────────────────────────
    plan = state.get("execution_plan")
    if plan:
        lines += [
            "## Execution Plan",
            "",
            f"**Project complexity:** {plan.get('estimated_complexity', 'unknown').upper()}",
            "",
            f"{plan.get('project_summary', '')}",
            "",
            "| Task | Agent | Dependencies |",
            "|------|-------|--------------|",
        ]
        for task in plan.get("tasks", []):
            deps = ", ".join(task.get("depends_on", [])) or "none"
            lines.append(
                f"| {task.get('task_id')} | {task.get('agent')} | {deps} |"
            )
        lines += ["", "---", ""]

    # ── Requirements ──────────────────────────────────────────
    req = state.get("requirements")
    if req:
        lines += [
            "## Requirements Analysis",
            "",
            "### Functional Requirements",
            "",
        ]
        for i, r in enumerate(req.get("functional", []), 1):
            lines.append(f"{i}. {r}")

        lines += [
            "",
            "### Non-Functional Requirements",
            "",
        ]
        for r in req.get("non_functional", []):
            lines.append(f"- {r}")

        lines += [
            "",
            "### Constraints",
            "",
        ]
        for r in req.get("constraints", []):
            lines.append(f"- {r}")

        if req.get("ambiguities"):
            lines += [
                "",
                "### Open Questions",
                "",
            ]
            for r in req.get("ambiguities", []):
                lines.append(f"- ❓ {r}")

        lines += [
            "",
            "### Priority MVP Features",
            "",
        ]
        for r in req.get("priority_features", []):
            lines.append(f"- 🎯 {r}")

        lines += ["", "---", ""]

    # ── Architecture ──────────────────────────────────────────
    arch = state.get("architecture")
    if arch:
        style = arch.get("style", "unknown")
        # Handle both enum string and raw string
        if "." in str(style):
            style = str(style).split(".")[-1]

        lines += [
            "## System Architecture",
            "",
            f"**Architecture style:** `{style}`",
            "",
            f"**Rationale:** {arch.get('rationale', '')}",
            "",
            "### Components",
            "",
            "| Component | Technology | Responsibility |",
            "|-----------|------------|----------------|",
        ]
        for c in arch.get("components", []):
            name  = c.get("name", "")
            tech  = c.get("technology", "")
            resp  = c.get("responsibility", "")[:80]
            lines.append(f"| {name} | {tech} | {resp} |")

        # Tech stack
        tech_stack = arch.get("tech_stack", {})
        if tech_stack:
            lines += [
                "",
                "### Technology Stack",
                "",
                "| Layer | Technology |",
                "|-------|------------|",
            ]
            for layer, tech in tech_stack.items():
                lines.append(f"| {layer.capitalize()} | {tech} |")

        lines += [
            "",
            "### Scalability",
            "",
            arch.get("scalability_notes", ""),
            "",
            "### Security Considerations",
            "",
        ]
        for s in arch.get("security_considerations", []):
            lines.append(f"- {s}")

        lines += ["", "---", ""]

    # ── Database schema ───────────────────────────────────────
    db = state.get("db_schema")
    if db:
        lines += [
            "## Database Schema",
            "",
            f"**Database:** {db.get('database_type', 'PostgreSQL')}",
            "",
        ]

        for table in db.get("tables", []):
            lines += [
                f"### Table: `{table.get('name')}`",
                "",
                f"_{table.get('description', '')}_",
                "",
                "| Column | Type | Nullable | Key | Description |",
                "|--------|------|----------|-----|-------------|",
            ]
            for col in table.get("columns", []):
                pk  = "🔑 PK" if col.get("primary_key") else ""
                fk  = f"→ {col.get('foreign_key')}" if col.get("foreign_key") else ""
                key = pk or fk or ""
                nullable = "YES" if col.get("nullable", True) else "NO"
                lines.append(
                    f"| `{col.get('name')}` | `{col.get('data_type')}` "
                    f"| {nullable} | {key} | {col.get('description', '')} |"
                )

            if table.get("indexes"):
                lines += [
                    "",
                    f"**Indexes:** {', '.join(f'`{i}`' for i in table.get('indexes', []))}",
                ]
            lines.append("")

        if db.get("relationships"):
            lines += [
                "### Relationships",
                "",
            ]
            for r in db.get("relationships", []):
                lines.append(f"- {r}")

        if db.get("design_decisions"):
            lines += [
                "",
                "### Design Decisions",
                "",
            ]
            for d in db.get("design_decisions", []):
                lines.append(f"- {d}")

        lines += ["", "---", ""]

    # ── API design ────────────────────────────────────────────
    api = state.get("api_design")
    if api:
        lines += [
            "## API Design",
            "",
            f"**Base URL:** `{api.get('base_url', '/api/v1')}`",
            f"**Authentication:** {api.get('authentication', '')}",
            f"**Rate Limiting:** {api.get('rate_limiting', '')}",
            f"**Versioning:** {api.get('versioning_strategy', '')}",
            "",
            "### Endpoints",
            "",
            "| Method | Path | Auth | Description |",
            "|--------|------|------|-------------|",
        ]
        for ep in api.get("endpoints", []):
            method = ep.get("method", "GET")
            # Handle both enum string and raw string
            if "." in str(method):
                method = str(method).split(".")[-1]
            path   = ep.get("path", "")
            auth   = "🔒" if ep.get("auth_required", True) else "🌐"
            desc   = ep.get("description", "")[:70]
            lines.append(f"| `{method}` | `{path}` | {auth} | {desc} |")

        lines += ["", "---", ""]

    # ── Review findings ───────────────────────────────────────
    if review:
        findings = review.get("findings", [])
        if findings:
            lines += [
                "## Review Findings",
                "",
            ]

            # Group by severity
            for severity in ["critical", "warning", "suggestion"]:
                severity_findings = [
                    f for f in findings
                    if f.get("severity", "").lower() == severity
                ]
                if not severity_findings:
                    continue

                emoji = {"critical": "🚨", "warning": "⚠️", "suggestion": "💡"}[severity]
                lines += [f"### {emoji} {severity.capitalize()}s", ""]

                for f in severity_findings:
                    lines += [
                        f"**[{f.get('component', '').upper()}]** {f.get('issue', '')}",
                        f"> **Fix:** {f.get('recommendation', '')}",
                        "",
                    ]

        lines += ["---", ""]

    # ── Performance metrics ───────────────────────────────────
    metrics = state.get("agent_metrics", [])
    if metrics:
        lines += [
            "## Pipeline Performance",
            "",
            "| Agent | Duration | LLM Time | Output Tokens | Attempts |",
            "|-------|----------|----------|---------------|----------|",
        ]
        total_duration = 0
        total_tokens   = 0
        for m in metrics:
            dur  = m.get("total_duration_ms", 0)
            llm  = m.get("llm_duration_ms", 0)
            tok  = m.get("output_tokens", 0)
            att  = m.get("attempts", 1)
            total_duration += dur
            total_tokens   += tok
            lines.append(
                f"| {m.get('agent')} | {dur:.0f}ms | {llm:.0f}ms "
                f"| {tok} | {att} |"
            )

        lines += [
            f"| **TOTAL** | **{total_duration:.0f}ms** | | **{total_tokens}** | |",
            "",
            "---",
            "",
        ]

    # ── Footer ─────────────────────────────────────────────────
    lines += [
        "_Generated by CodeForge AI — Multi-Agent Software Engineering Platform_",
        "",
        "_Agents: Planner → Requirement → Architecture → Database → API Design → Reviewer_",
        "",
        "_LLM: llama-3.3-70b-versatile via Groq | RAG: Qdrant + BAAI/bge-base-en-v1.5_",
    ]

    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────
# HTML generator
# ─────────────────────────────────────────────────────────────

def generate_html(markdown_content: str, project_idea: str) -> str:
    """
    Wrap the Markdown content in a clean, self-contained HTML page.
    Uses a CSS stylesheet embedded in the <head> — no external dependencies.
    The HTML renders the Markdown as formatted text.
    """

    # Convert basic Markdown to HTML manually
    # (avoiding a markdown library dependency)
    html_content = markdown_content

    # We'll use a simple approach: embed the markdown in a <pre>-like
    # styled div, then apply CSS to make it readable.
    # For production you'd use python-markdown, but this keeps deps minimal.

    title = project_idea[:60] if project_idea else "CodeForge AI Report"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>CodeForge AI — {title}</title>
    <style>
        * {{ box-sizing: border-box; margin: 0; padding: 0; }}

        body {{
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI',
                         Roboto, sans-serif;
            background: #0f1117;
            color: #e6edf3;
            line-height: 1.7;
            padding: 0;
        }}

        .header {{
            background: linear-gradient(135deg, #1a1f2e 0%, #0d1117 100%);
            border-bottom: 1px solid #30363d;
            padding: 32px 40px;
        }}

        .header h1 {{
            font-size: 28px;
            font-weight: 700;
            color: #58a6ff;
            margin-bottom: 8px;
        }}

        .header p {{
            color: #8b949e;
            font-size: 14px;
        }}

        .container {{
            max-width: 1100px;
            margin: 0 auto;
            padding: 40px;
        }}

        /* Section cards */
        .section {{
            background: #161b22;
            border: 1px solid #30363d;
            border-radius: 12px;
            padding: 28px 32px;
            margin-bottom: 24px;
        }}

        .section h2 {{
            font-size: 20px;
            font-weight: 600;
            color: #58a6ff;
            border-bottom: 1px solid #21262d;
            padding-bottom: 12px;
            margin-bottom: 20px;
        }}

        .section h3 {{
            font-size: 16px;
            font-weight: 600;
            color: #e6edf3;
            margin: 20px 0 12px;
        }}

        /* Tables */
        table {{
            width: 100%;
            border-collapse: collapse;
            font-size: 14px;
            margin: 16px 0;
        }}

        th {{
            background: #21262d;
            color: #8b949e;
            padding: 10px 14px;
            text-align: left;
            font-weight: 500;
            font-size: 12px;
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }}

        td {{
            padding: 10px 14px;
            border-bottom: 1px solid #21262d;
            vertical-align: top;
        }}

        tr:last-child td {{ border-bottom: none; }}
        tr:hover td {{ background: #1c2128; }}

        /* Code / inline code */
        code {{
            background: #21262d;
            color: #ff7b72;
            padding: 2px 6px;
            border-radius: 4px;
            font-family: 'SFMono-Regular', Consolas, monospace;
            font-size: 13px;
        }}

        /* Blockquote for summary */
        blockquote {{
            border-left: 3px solid #58a6ff;
            padding: 12px 16px;
            margin: 16px 0;
            background: #1c2128;
            border-radius: 0 6px 6px 0;
            color: #8b949e;
            font-style: italic;
        }}

        /* Score badges */
        .badge {{
            display: inline-block;
            padding: 3px 10px;
            border-radius: 20px;
            font-size: 12px;
            font-weight: 600;
        }}

        .badge-green  {{ background: #1a4731; color: #3fb950; }}
        .badge-yellow {{ background: #3d2e00; color: #d29922; }}
        .badge-red    {{ background: #3d1a1a; color: #f85149; }}
        .badge-blue   {{ background: #1a2f4a; color: #58a6ff; }}

        /* Finding severity colors */
        .critical   {{ color: #f85149; font-weight: 600; }}
        .warning    {{ color: #d29922; font-weight: 600; }}
        .suggestion {{ color: #58a6ff; }}

        /* Lists */
        ul, ol {{
            padding-left: 24px;
            margin: 8px 0;
        }}

        li {{ margin-bottom: 6px; color: #c9d1d9; }}

        p {{ margin: 8px 0; color: #c9d1d9; }}

        /* Footer */
        .footer {{
            text-align: center;
            padding: 32px;
            color: #484f58;
            font-size: 13px;
            border-top: 1px solid #21262d;
            margin-top: 40px;
        }}

        /* Metrics bar */
        .metrics-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
            gap: 16px;
            margin: 16px 0;
        }}

        .metric-card {{
            background: #21262d;
            border-radius: 8px;
            padding: 16px;
            text-align: center;
        }}

        .metric-value {{
            font-size: 24px;
            font-weight: 700;
            color: #58a6ff;
        }}

        .metric-label {{
            font-size: 12px;
            color: #8b949e;
            margin-top: 4px;
        }}
    </style>
</head>
<body>

<div class="header">
    <h1>🔧 CodeForge AI — Project Blueprint</h1>
    <p>Multi-Agent Software Engineering Platform &nbsp;|&nbsp;
       llama-3.3-70b-versatile via Groq &nbsp;|&nbsp;
       RAG: Qdrant + BAAI/bge-base-en-v1.5</p>
</div>

<div class="container">
    <!-- Content rendered from markdown -->
    <div id="content">
        {_markdown_to_html_sections(markdown_content)}
    </div>
</div>

<div class="footer">
    Generated by CodeForge AI &nbsp;·&nbsp;
    Agents: Planner → Requirement → Architecture → Database → API Design → Reviewer
</div>

</body>
</html>"""


def _markdown_to_html_sections(md: str) -> str:
    """
    Convert Markdown to basic HTML sections.
    Handles: headers, tables, lists, blockquotes, inline code, bold.
    Simple implementation — no external dependencies.
    """
    lines = md.split("\n")
    html_lines = []
    in_table = False
    in_list = False
    in_section = False

    def close_table():
        nonlocal in_table
        if in_table:
            html_lines.append("</tbody></table>")
            in_table = False

    def close_list():
        nonlocal in_list
        if in_list:
            html_lines.append("</ul>")
            in_list = False

    def inline_format(text: str) -> str:
        """Apply inline formatting: bold, inline code."""
        import re
        # Bold: **text**
        text = re.sub(r'\*\*(.+?)\*\*', r'<strong>\1</strong>', text)
        # Inline code: `text`
        text = re.sub(r'`([^`]+)`', r'<code>\1</code>', text)
        # Italic: _text_
        text = re.sub(r'_(.+?)_', r'<em>\1</em>', text)
        return text

    for line in lines:
        stripped = line.strip()

        # Horizontal rule
        if stripped == "---":
            close_table()
            close_list()
            if in_section:
                html_lines.append("</div>")
                in_section = False
            continue

        # H1
        if stripped.startswith("# ") and not stripped.startswith("## "):
            close_table(); close_list()
            text = inline_format(stripped[2:])
            html_lines.append(f'<div class="section"><h2>{text}</h2>')
            in_section = True
            continue

        # H2
        if stripped.startswith("## "):
            close_table(); close_list()
            if in_section:
                html_lines.append("</div>")
            text = inline_format(stripped[3:])
            html_lines.append(f'<div class="section"><h2>{text}</h2>')
            in_section = True
            continue

        # H3
        if stripped.startswith("### "):
            close_table(); close_list()
            text = inline_format(stripped[4:])
            html_lines.append(f'<h3>{text}</h3>')
            continue

        # Blockquote
        if stripped.startswith("> "):
            close_table(); close_list()
            text = inline_format(stripped[2:])
            html_lines.append(f'<blockquote>{text}</blockquote>')
            continue

        # Table row
        if stripped.startswith("|"):
            cells = [c.strip() for c in stripped.split("|")[1:-1]]

            # Skip separator rows
            if all(set(c.replace("-", "").replace(":", "")) <= {" ", ""} for c in cells):
                continue

            if not in_table:
                html_lines.append('<table><thead><tr>')
                for cell in cells:
                    html_lines.append(f'<th>{inline_format(cell)}</th>')
                html_lines.append('</tr></thead><tbody>')
                in_table = True
            else:
                html_lines.append('<tr>')
                for cell in cells:
                    html_lines.append(f'<td>{inline_format(cell)}</td>')
                html_lines.append('</tr>')
            continue

        # End table if we hit a non-table line
        if in_table and not stripped.startswith("|"):
            close_table()

        # List items
        if stripped.startswith("- ") or stripped.startswith("* "):
            if not in_list:
                html_lines.append("<ul>")
                in_list = True
            text = inline_format(stripped[2:])
            html_lines.append(f"<li>{text}</li>")
            continue

        # Numbered list
        import re
        num_match = re.match(r'^(\d+)\. (.+)$', stripped)
        if num_match:
            if not in_list:
                html_lines.append("<ol>")
                in_list = True
            text = inline_format(num_match.group(2))
            html_lines.append(f"<li>{text}</li>")
            continue

        # End list
        if in_list and stripped and not (stripped.startswith("-") or stripped.startswith("*")):
            close_list()

        # Empty line
        if not stripped:
            close_table()
            close_list()
            html_lines.append("")
            continue

        # Regular paragraph
        text = inline_format(stripped)
        html_lines.append(f"<p>{text}</p>")

    close_table()
    close_list()
    if in_section:
        html_lines.append("</div>")

    return "\n".join(html_lines)


# ─────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Generate Markdown + HTML report from pipeline run"
    )
    parser.add_argument(
        "--file",
        type=str,
        default=None,
        help="Path to specific run JSON file. Defaults to latest."
    )
    args = parser.parse_args()

    # Load the report
    if args.file:
        data = load_specific_report(args.file)
        source_file = args.file
    else:
        data, source_file = load_latest_report("reports")

    print(f"Generating report from: {source_file}")

    project_idea = data.get("project_idea", "Unknown project")

    # Generate Markdown
    markdown = generate_markdown(data)

    # Generate HTML
    html = generate_html(markdown, project_idea)

    # Save both
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    os.makedirs("reports", exist_ok=True)

    md_path   = f"reports/report_{timestamp}.md"
    html_path = f"reports/report_{timestamp}.html"

    with open(md_path, "w", encoding="utf-8") as f:
        f.write(markdown)

    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html)

    print(f"Markdown report : {md_path}")
    print(f"HTML report     : {html_path}")
    print(f"\nOpen the HTML file in your browser:")
    print(f"  {os.path.abspath(html_path)}")


if __name__ == "__main__":
    main()