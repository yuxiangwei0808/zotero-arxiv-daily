"""Private signals stay local. Only the public paper and approved labels leave this module."""
from dataclasses import dataclass, field
from datetime import date, datetime
from difflib import SequenceMatcher
from pathlib import Path
import re
import sqlite3

import numpy as np

from .protocol import CorpusPaper, Paper


def local_library(path):
    # Read a closed library or a consistent offline snapshot.
    uri = Path(path).resolve().as_uri() + "?mode=ro&immutable=1"
    db = sqlite3.connect(uri, uri=True)
    try:
        rows = db.execute("""
        WITH RECURSIVE folders(id,path) AS (
          SELECT collectionID,collectionName FROM collections WHERE parentCollectionID IS NULL
          UNION ALL SELECT collectionID,path || '/' || collectionName
          FROM collections JOIN folders ON parentCollectionID=id
        )
        SELECT i.dateAdded, max(CASE WHEN fieldName='title' THEN v.value END),
               max(CASE WHEN fieldName='abstractNote' THEN v.value END),
               group_concat(distinct path)
        FROM items i JOIN itemTypes USING(itemTypeID)
        JOIN itemData USING(itemID) JOIN fields USING(fieldID)
        JOIN itemDataValues v USING(valueID)
        LEFT JOIN collectionItems USING(itemID) LEFT JOIN folders ON collectionID=id
        WHERE typeName IN ('preprint','journalArticle','conferencePaper')
          AND fieldName IN ('title','abstractNote') AND itemID NOT IN (SELECT itemID FROM deletedItems)
        GROUP BY itemID""")
        return [CorpusPaper(t, a or "", datetime.fromisoformat(d), paths.split(",") if paths else [])
                for d, t, a, paths in rows if t]
    finally:
        db.close()


def canonical(title):
    return re.sub(r"\W+", "", title.casefold())


def identity(url):
    return re.sub(r"v\d+$", "", url.split("?")[0].rstrip("/").split("/")[-1])


@dataclass
class Pick:
    paper: Paper
    raw: object
    topic: str
    score: float
    lane: str
    reason: str
    tags: list = field(default_factory=list)
    review: dict = field(default_factory=dict)
    basis: str = "Abstract only"
    high_impact: bool = False
    disagreement: bool = False


def projects(profile):
    return [p for p in profile.get("projects", []) if p["name"] not in profile.get("excluded", [])
            and p["status"] not in ("completed", "archived")]


def decay(day, half_life):
    return 0.5 ** (max(0, (date.today() - day).days) / half_life)


def rank(items, corpus, profile, encoder, cfg):
    topics = profile["topics"]
    active = projects(profile)
    refs = [f"{name}: {', '.join(words)}" for name, words in topics.items()]
    refs += [p["question"] + " " + p["bottleneck"] for p in active]
    refs += [f"{c.title} {' '.join(c.paths)} {c.abstract}" for c in corpus]
    texts = [p.title + " " + p.abstract for p, _ in items]
    similarities = np.clip(encoder.get_similarity_score(texts, refs), 0, 1)
    library_weights = [0.45 + 0.55 * decay(c.added_date.date(), 45) for c in corpus]
    project_weights = [p["priority"] / 10 * decay(date.fromisoformat(p["updated"]), 90)
                       for p in active]
    ranked = []
    for (paper, raw), text, row in zip(items, texts, similarities):
        affinity = {}
        def contains(words, value):
            return any(re.search(r"\b" + re.escape(w) + r"s?\b", value, re.I) for w in words)
        blocked = {k for k, words in profile.get("anchors", {}).items() if not contains(words, text)}
        hits = set()
        titles = set()
        for j, (name, words) in enumerate(topics.items()):
            words = words + profile.get("keywords", {}).get(name, [])
            if contains(words, text):
                hits.add(name)
                if contains(words, paper.title):
                    titles.add(name)
            affinity[name] = min(1, float(row[j]) + .24*(name in hits) + .14*(name in titles))
        matches = row[len(topics):len(topics)+len(active)] * project_weights
        for p, score in zip(active, matches):
            affinity[p["topic"]] = max(affinity[p["topic"]], float(score))
        for name in blocked:
            affinity.pop(name, None)
        if not affinity:
            continue
        labels = sorted(affinity, key=affinity.get, reverse=True)
        top = labels[0]
        broad = affinity[top]
        library = max(row[-len(corpus):] * library_weights, default=0) if corpus else 0
        project = max((m for m, p in zip(matches, active) if p["topic"] not in blocked), default=0)
        # Keep a strong niche match even when other sources have little coverage.
        score = max(.4 * library + .4 * project + .2 * broad, .72 * max(library, project, broad))
        score = min(1, score + .08*(top in hits) + .06*(top in titles))
        lane = "transfer" if top == "Method transfer" else (
            "direct" if max(project, library) >= .48 else "adjacent")
        reason = max([(library, "Zotero match"), (project, "Project question"),
                      (broad, "Topic match")])[1]
        if cfg.connections and top in hits:
            related = [p for p in active if p["topic"] == top]
            if related:
                project_ref = max(related, key=lambda p:p["priority"])
                reason = "Question to bring to this paper · " + project_ref["question"]
        if lane == "transfer" and cfg.connections:
            for term, idea in profile.get("transfer_ideas", {}).items():
                if contains([term], text):
                    reason = "Transfer hypothesis · " + idea
                    break
        if score >= cfg.minimum:
            ranked.append(Pick(paper, raw, top, float(score), lane, reason,
                               [k for k in labels[1:3] if affinity[k] >= max(.4, broad-.1)]))
    ranked.sort(key=lambda p: -p.score)
    return select(ranked, cfg.shortlist)


def select(pool, limit):
    """Soft 7/3/2 preference, with a quality floor relative to the best remaining match."""
    chosen = []
    remaining = list(pool)
    for i in range(limit):
        if not remaining:
            break
        target = (["direct"]*7 + ["adjacent"]*3 + ["transfer"]*2)[i % 12]
        def merit(p):
            repeats = sum(q.topic == p.topic for q in chosen)
            return p.score + .10 * (p.lane == target) - .04 * min(4, repeats)
        best = max(remaining, key=merit)
        chosen.append(best)
        title = canonical(best.paper.title)
        remaining = [p for p in remaining if identity(p.paper.url) != identity(best.paper.url)
                     and SequenceMatcher(None, canonical(p.paper.title), title).ratio() < .91]
    return sorted(chosen, key=lambda p: -p.score)
