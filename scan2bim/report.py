"""Reconstruction quality report (HTML + JSON) written into the job directory."""
from __future__ import annotations

import html
import json
import time
from collections import Counter
from pathlib import Path

from .bim.model import BuildingModel


def _fmt_mm(v):
    return "–" if v is None else f"{v * 1000:.1f} mm"


def _fmt_pct(v):
    return "–" if v is None else f"{v * 100:.0f}%"


def _models() -> dict:
    try:
        from .segmentation.registry import status
        return status()
    except Exception as exc:  # noqa: BLE001 - the report must still be written
        return {"error": [{"name": str(exc), "kind": "-", "available": False, "status": "registry failed"}]}


def _limitations(model: BuildingModel, state: dict) -> list[str]:
    """Measured, data-driven limitations of this reconstruction (not boilerplate)."""
    out = []
    els = [e for e in model.elements if e.status != "rejected"]
    est = sum(1 for e in els if e.category == "wall" and str((e.properties or {}).get("thickness_source", "")).startswith("estimated"))
    walls = sum(1 for e in els if e.category == "wall")
    if walls:
        out.append(f"{est}/{walls} walls were observed from one side only: their thickness is estimated, not measured.")
    inferred = sum(1 for e in els if e.category == "wall" and (e.properties or {}).get("inferred_intervals_m"))
    if inferred:
        out.append(f"{inferred} exterior walls contain lengths without scan evidence (occlusion), recorded per wall "
                   "as inferred intervals.")
    unk = sum(1 for e in els if e.category == "unclassified")
    if unk:
        out.append(f"{unk} residual objects have no reliable class (kept for review, not exported as BIM objects "
                   "unless configured).")
    seg = state["stages"].get("segmentation", {}).get("result") or {}
    if seg.get("model") == "geometric":
        out.append(f"Semantic network not used: {seg.get('reason', 'geometric mode')}.")
    fm = seg.get("furniture_model") or {}
    if fm and not fm.get("ran"):
        out.append(f"Furniture model {fm.get('model')} did not run: {fm.get('reason')}.")
    fails = state["stages"].get("reconstruction", {}).get("result", {}).get("failed_regions") or []
    if fails:
        out.append(f"{len(fails)} region(s) failed to reconstruct: {[f['region'] for f in fails]}.")
    out.append("Water surfaces return no laser points: pool depth is not measurable.")
    return out


def write_report(job_dir: Path, model: BuildingModel, state: dict) -> dict:
    val = json.loads((job_dir / "validation_report.json").read_text()) if (job_dir / "validation_report.json").exists() else {}
    ifcv = json.loads((job_dir / "ifc_validation.json").read_text()) if (job_dir / "ifc_validation.json").exists() else {}
    summary = val.get("summary", {})
    overall = summary.get("overall", {})
    cats = summary.get("by_category", {})
    issues = val.get("issues", [])
    icp = val.get("global_alignment", {})
    src = state["stages"].get("ingest", {}).get("result", {})
    timings = {s: round(v.get("seconds", 0), 1) for s, v in state["stages"].items() if v.get("seconds")}
    status_counts = Counter(e.status for e in model.elements)
    data = {"generated": time.time(), "source": src, "overall": overall, "by_category": cats,
            "global_alignment": icp, "issues": Counter(i["type"] for i in issues), "status_counts": status_counts,
            "ifc": {k: ifcv.get(k) for k in ("schema", "valid", "schema_error_count", "geometry_checked",
                                              "entity_counts")}, "timings_s": timings,
            "config": state.get("config"),
            "dl": state["stages"].get("segmentation", {}).get("result"),
            "point_cloud_analysis": state["stages"].get("features", {}).get("result", {}).get("analysis"),
            "models": _models(),
            "relationships": model.metadata.get("relationship_graph"),
            "relationship_issues_sample": (model.metadata.get("relationship_issues") or [])[:30],
            "materials": state["stages"].get("assembly", {}).get("result", {}).get("materials"),
            "failed_regions": state["stages"].get("reconstruction", {}).get("result", {}).get("failed_regions"),
            "limitations": _limitations(model, state)}
    (job_dir / "report.json").write_text(json.dumps(data, indent=1, default=str))

    def _row(k, v):
        conf = "–" if v["mean_confidence"] is None else f"{v['mean_confidence']:.2f}"
        return (f"<tr><td>{html.escape(k)}</td><td>{v['count']}</td><td>{v['uncertain']}</td>"
                f"<td>{v['evaluated']}</td><td>{v['within_tolerance']}</td><td>{_fmt_mm(v['mean_deviation_m'])}</td>"
                f"<td>{_fmt_mm(v['median_of_p95_m'])}</td><td>{_fmt_pct(v['mean_coverage'])}</td><td>{conf}</td></tr>")

    rows = "".join(_row(k, v) for k, v in sorted(cats.items()))
    issue_rows = "".join(f"<tr><td>{html.escape(t)}</td><td>{n}</td></tr>" for t, n in Counter(i["type"] for i in issues).most_common())
    dl = data["dl"] or {}
    page = f"""<!doctype html><html><head><meta charset="utf-8"><title>Reconstruction quality report</title>
<style>body{{font:14px system-ui,sans-serif;margin:32px;color:#1d2433;max-width:1100px}}
table{{border-collapse:collapse;margin:12px 0 24px}}td,th{{border:1px solid #d5dae3;padding:6px 10px;text-align:right}}
th{{background:#eef1f6}}td:first-child,th:first-child{{text-align:left}}h2{{margin-top:28px}}.k{{color:#5b6475}}</style></head><body>
<h1>Reconstruction quality report</h1>
<p class="k">Project: {html.escape(model.project_name)} · generated {time.strftime('%Y-%m-%d %H:%M')}</p>
<h2>Input</h2><p>{src.get('points', 0):,} points · {src.get('scans', 0)} scan(s) · colour: {src.get('has_color')} · CRS: {html.escape(str(src.get('crs_epsg') or 'not declared'))}</p>
<h2>Overall deviation (original-resolution scan → model)</h2>
<table><tr><th>Metric</th><th>Value</th></tr>
<tr><td>Point-weighted mean deviation</td><td>{_fmt_mm(overall.get('weighted_mean_deviation_m'))}</td></tr>
<tr><td>Point-weighted median deviation</td><td>{_fmt_mm(overall.get('weighted_median_deviation_m'))}</td></tr>
<tr><td>Point-weighted 95th percentile</td><td>{_fmt_mm(overall.get('weighted_p95_deviation_m'))}</td></tr>
<tr><td>Elements evaluated</td><td>{overall.get('elements_evaluated', 0)}</td></tr>
<tr><td>Tolerance</td><td>{_fmt_mm(summary.get('tolerance_m'))}</td></tr>
<tr><td>Global ICP residual translation / rotation</td><td>{_fmt_mm(icp.get('residual_translation_m'))} / {icp.get('residual_rotation_deg', 0):.3f}°</td></tr>
<tr><td>ICP inlier RMSE / fitness</td><td>{_fmt_mm(icp.get('inlier_rmse'))} / {icp.get('fitness', 0):.2f}</td></tr></table>
<h2>Elements</h2><table><tr><th>Category</th><th>Count</th><th>Uncertain</th><th>Evaluated</th><th>Within tol.</th><th>Mean dev.</th><th>Median P95</th><th>Coverage</th><th>Confidence</th></tr>{rows}</table>
<h2>Issues</h2><table><tr><th>Type</th><th>Count</th></tr>{issue_rows or '<tr><td>none</td><td>0</td></tr>'}</table>
<h2>IFC</h2><p>Schema {html.escape(str(ifcv.get('schema')))} · valid: {ifcv.get('valid')} · schema errors: {ifcv.get('schema_error_count')} · geometry checked: {ifcv.get('geometry_checked')}</p>
<h2>Semantic segmentation</h2><p>{html.escape(json.dumps(dl))}</p>
<h2>Point-cloud analysis</h2><p>{html.escape(json.dumps(data["point_cloud_analysis"]))}</p>
<h2>Models used</h2><table><tr><th>Task</th><th>Model</th><th>Kind</th><th>Available</th><th>Status</th></tr>{"".join(
    f"<tr><td>{html.escape(t)}</td><td>{html.escape(m['name'])}</td><td>{m['kind']}</td><td>{m['available']}</td>"
    f"<td>{html.escape(str(m['status']))}</td></tr>" for t, ms in data["models"].items() for m in ms)}</table>
<h2>BIM relationships</h2><p>{html.escape(json.dumps(data["relationships"]))}</p>
<h2>Materials</h2><p>{html.escape(json.dumps(data["materials"]))}</p>
<h2>Limitations</h2><ul>{"".join(f"<li>{html.escape(x)}</li>" for x in data["limitations"])}</ul>
<h2>Method notes</h2><ul>
<li>Deviations are computed against original-resolution scan points associated with each element surface (within {0.08*1000:.0f} mm and, where the scan carries normals, parallel to the surface).</li>
<li>Coverage is the fraction of the element's observable surface that has scan points within the coverage tolerance; unobserved faces (e.g. the far side of single-sided walls) are excluded and their thickness is marked as estimated.</li>
<li>Elements marked <b>uncertain</b> lack sufficient evidence (single observed face, low coverage, deviation above tolerance, or unknown object class) and should be reviewed.</li></ul>
<h2>Timings (s)</h2><p>{html.escape(json.dumps(timings))}</p></body></html>"""
    (job_dir / "report.html").write_text(page)
    return {"report": "report.html", "status_counts": dict(status_counts)}
