# src/depressor/xai/report.py
from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional
import json
import os
import html

@dataclass
class ExplanationRecord:
    text: str
    task: str
    tokens: List[str]
    attr: List[float]
    proba: List[float] | Dict[str, float]
    pred_idx: int | None
    provider: str
    meta: Dict[str, Any]
    faithfulness: Dict[str, Any] | None = None
    consistency: Dict[str, float] | None = None

def save_json(records: List[ExplanationRecord], path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump([asdict(r) for r in records], f, indent=2)

def save_html(records: List[ExplanationRecord], path: str, title: str = "XAI Report") -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    def colored_token(tok: str, score: float) -> str:
        # simple inline gradient: blue for positive, red for negative, alpha ~ |score|
        score = max(-1.0, min(1.0, score))
        a = min(0.9, abs(score) * 1.1)
        if score >= 0:
            color = f"rgba(0, 120, 255, {a:.2f})"
        else:
            color = f"rgba(230, 0, 0, {a:.2f})"
        return f'<span style="background:{color}; padding:1px 3px; border-radius:4px; margin:1px">{html.escape(tok)}</span>'

    rows = []
    for i, r in enumerate(records):
        text_html = " ".join(colored_token(t, s) for t, s in zip(r.tokens, r.attr))
        pred = r.pred_idx if r.pred_idx is not None else "-"
        provider = html.escape(r.provider)
        faith = r.faithfulness or {}
        auc = faith.get("auc", None)
        auc_str = f"{auc:.3f}" if isinstance(auc, (int, float)) else "-"
        rows.append(f"""
            <div style="border:1px solid #e5e7eb; border-radius:10px; padding:12px; margin:12px 0">
                <div style="font-weight:600;">#{i+1} — Task: {html.escape(r.task)} | Pred idx: {pred} | Provider: {provider} | Deletion AUC: {auc_str}</div>
                <div style="margin-top:8px; font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;">
                    {text_html}
                </div>
            </div>
        """)

    html_doc = f"""
<!doctype html>
<html>
<head>
  <meta charset="utf-8" />
  <title>{html.escape(title)}</title>
  <meta name="viewport" content="width=device-width, initial-scale=1" />
</head>
<body style="max-width: 960px; margin: 0 auto; font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, Helvetica, Arial;">
  <h1 style="margin: 20px 0;">{html.escape(title)}</h1>
  {''.join(rows)}
  <p style="color:#6b7280">Positive attributions = blue (supporting); Negative = red (contradicting). Deletion AUC lower is better.</p>
</body>
</html>
"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(html_doc)

class ReportBuilder:
    def __init__(self):
        self._records: List[ExplanationRecord] = []

    def add(self, rec: ExplanationRecord) -> None:
        self._records.append(rec)

    def to_list(self) -> List[ExplanationRecord]:
        return list(self._records)

    def save(self, json_path: Optional[str] = None, html_path: Optional[str] = None, title: str = "XAI Report") -> None:
        if json_path:
            save_json(self._records, json_path)
        if html_path:
            save_html(self._records, html_path, title=title)
