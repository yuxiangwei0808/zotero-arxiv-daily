from collections import defaultdict
from datetime import date
from html import escape
import re
from urllib.parse import urlsplit


def link(url, label):
    try:
        if url and urlsplit(url).scheme == "https" and urlsplit(url).hostname:
            return f'<a style="color:#08685d" href="{escape(url)}">{escape(label)}</a>'
    except ValueError:
        pass
    return ""


def priority(p):
    return "Must read" if p.score >= .8 else "High" if p.score >= .6 else "Explore"


def card(p, cfg):
    a, r = p.paper, p.review
    authors = ", ".join(a.authors[:8]) + (" et al." if len(a.authors)>8 else "")
    byline = " · ".join(filter(None, [authors, ", ".join(r.get("affiliations", []))]))
    code = re.search(r"https://(?:github|gitlab)\.com/[\w.-]+/[\w.-]+",
                     a.abstract + " " + (a.full_text or "")[:3000])
    links = " &nbsp;·&nbsp; ".join(filter(None, [link(a.url, "arXiv"), link(a.pdf_url, "PDF"),
                                           link(code[0].rstrip("."), "Code") if code else ""]))
    meta = [priority(p), f"{round(p.score*10)}/10 match"]
    if p.lane == "transfer":
        meta.append("Method transfer")
    if p.basis == "Abstract only":
        meta.append("Abstract only")
    out = [f"""<div style="padding:20px 0;border-bottom:1px solid #d9e4e2">
    <div style="color:#08685d;font-size:13px;font-weight:bold">{' · '.join(meta)}</div>
    <h3 style="font:bold 22px/1.25 Georgia,serif;margin:6px 0">{escape(a.title)}</h3>
    <div style="color:#546572;font-size:13px">{escape(byline)}</div>
    <div style="margin-top:6px;font-size:14px;font-weight:bold">{links}</div>"""]
    if not r:
        out.append("<p><b>Original abstract</b> &nbsp;" + escape(a.abstract) + "</p>")
        return "".join(out) + "</div>"

    out.append(f'<p style="margin:14px 0;font-size:17px"><b>The idea</b> &nbsp;{escape(r["summary"])}</p>')
    if cfg.connections and (r.get("connection") or not cfg.share_context):
        connection = r.get("connection") or p.reason
        out.append('<div style="background:#edf7f3;border-left:3px solid #168272;padding:10px 14px">'
                   '<b style="color:#09594f">Why it matters</b><br>' + escape(connection) + '</div>')
    if not cfg.compact:
        out.append('<p style="margin:14px 0 0"><b>Key contributions</b></p>'
                   '<ul style="padding-left:20px;margin:4px 0">' + "".join(
                       "<li>"+escape(v)+"</li>" for v in r["contributions"]) + "</ul>")

    def note(label, text, color="#17435a"):
        if text:
            out.append(f'<p style="margin:12px 0 0"><b style="color:{color}">{label}</b>'
                       f' &nbsp;{escape(text)}</p>')

    evidence = " ".join(r["evidence"].split())
    note("Evidence", re.split(r"(?<=[.!?])\s+", evidence, maxsplit=1)[0])
    combined = r.get("synthesis") and not r.get("conflict")
    if combined:
        note("Assessment", r["synthesis"], "#914419")
    else:
        note("Caveat", r.get("critique"), "#914419")
        note("Second view", r.get("second"))
        note("Unresolved disagreement", r.get("conflict"), "#914419")
        note("Assessment", r.get("synthesis"))
    note("Evidence check", r.get("astra"))
    if not cfg.compact:
        note("Next test", r.get("astra_test") or (None if combined else r.get("experiment")))
    if cfg.connections:
        note("For your draft", r.get("manuscript"))
    return "".join(out) + "</div>"


def render(picks, profile, cfg):
    groups = defaultdict(list)
    for p in picks:
        groups[p.topic].append(p)
    name = escape(profile.get("researcher", "").split(" ")[0])
    title = (name + "’s " if name else "") + "Research Digest"
    count = f"{len(picks)} paper" + ("" if len(picks) == 1 else "s")
    out = [f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1"></head>
    <body style="background:#edf1f2;margin:0;color:#1a3040;font:16px/1.5 Arial,sans-serif">
    <div style="max-width:680px;margin:auto;background:white;overflow-wrap:anywhere">
    <div style="background:#123445;color:white;padding:22px 20px;border-top:5px solid #34ac91">
    <div style="color:#b5e0d8;font-size:14px">{date.today():%A, %B %d, %Y} &nbsp;·&nbsp; {count}</div>
    <h1 style="font:30px/1.2 Georgia,serif;margin:6px 0 0">{title}</h1></div>
    <div style="padding:18px 20px">"""]
    if cfg.dry_run or cfg.test_mode:
        out.append('<b style="color:#965817">LOCAL PREVIEW · No email sent</b>')
    if not picks:
        out.append("<p>No new papers met the relevance threshold.</p>")
    elif len(picks) > 3:
        out.append('<h2 style="font-size:18px;margin:0 0 8px">Top picks</h2>'
                   '<ol style="margin:0;padding-left:22px">')
        for p in picks[:3]:
            out.append('<li style="margin-bottom:6px">' +
                       (link(p.paper.url, p.paper.title) or escape(p.paper.title)) + '</li>')
        out.append('</ol>')
    for topic, group in groups.items():
        out.append('<h2 style="background:#163f51;color:white;font-size:18px;line-height:1.3;'
                   f'padding:10px 14px;margin:20px 0 0">{escape(topic)}</h2>')
        out.extend(card(p, cfg) for p in group)
    return "".join(out) + "</div></div></body></html>"
