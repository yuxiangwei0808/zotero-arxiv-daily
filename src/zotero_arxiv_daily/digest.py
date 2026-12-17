"""Opt-in arXiv digest. Record delivery only after SMTP acceptance."""
import hashlib
import json
from contextlib import ExitStack, closing
from datetime import date
from pathlib import Path
import os
import sqlite3

from loguru import logger
from openai import OpenAI

from .analysis import Analyst
from .newsletter import render
from .opencode import GoAnalyst, escalate, go_client
from .ranking import canonical, identity, local_library, rank, select
from .utils import send_email


def analyze(analyst, picks, profile, retriever, state):
    cfg = analyst.cfg
    for i, p in enumerate(picks):
        task = "deep" if cfg.provider == "openai" and i < cfg.deep_count and not cfg.test_mode else "review"
        try:
            if not cfg.test_mode:
                cache = state / (hashlib.sha256(p.paper.url.encode()).hexdigest() + ".txt")
                if not cache.exists():
                    content = retriever.full_text(p.raw)
                    if content:
                        cache.write_text(content, encoding="utf8")
                if cache.exists():
                    p.paper.full_text = cache.read_text(encoding="utf8")
        except Exception:
            logger.warning("Extraction failed. Using abstract.")
        try:
            analyst.review(p, profile, task)
        except Exception:
            logger.warning("One review unavailable. Showing original abstract.")
    if cfg.provider == "go" and not cfg.test_mode:
        for p in picks[:cfg.go.second_count]:
            if p.review and p.basis == "Paper excerpts":
                try:
                    analyst.compare(p)
                except Exception:
                    logger.warning("Second review or synthesis unavailable. Keeping completed reviews.")
        try:
            escalate(analyst, picks, profile)
        except Exception:
            logger.warning("Astra check unavailable. Keeping Go reviews.")
    cost = analyst.db.execute("SELECT total(usd) FROM usage WHERE day LIKE strftime('%Y-%m%', 'now')").fetchone()[0]
    logger.info("Estimated UTC month spend including reservations USD {:.4f}", cost)


def run_digest(executor):
    config = executor.config
    cfg = config.digest
    if not cfg.profile:
        raise ValueError("Set digest.profile to a private JSON file outside the checkout")
    profile = json.loads(Path(cfg.profile).read_text(encoding="utf-8-sig"))
    state = Path(cfg.state)
    state.mkdir(parents=True, exist_ok=True, mode=0o700)
    with closing(sqlite3.connect(state / "history.sqlite")) as db, ExitStack() as clients:
        db.execute("""CREATE TABLE IF NOT EXISTS sent(
            id TEXT PRIMARY KEY, title TEXT, day TEXT, topic TEXT, score REAL, saved INTEGER)""")
        corpus = executor.filter_corpus(local_library(cfg.zotero_db) if cfg.zotero_db
                                        else executor.fetch_zotero_corpus())
        known = {canonical(c.title) for c in corpus}
        with db:
            db.executemany("UPDATE sent SET saved=1 WHERE title=?", [(t,) for t in known])
        history = dict(db.execute("SELECT id,title FROM sent"))
        known.update(history.values())
        retriever = executor.retrievers["arxiv"]
        items = [(retriever.metadata(raw), raw) for raw in retriever._retrieve_raw_papers()
                 if identity(raw.entry_id) not in history and canonical(raw.title) not in known]
        pool = rank(items, corpus, profile, executor.reranker, cfg) if items else []
        analyst = None
        if cfg.test_mode:
            pool = pool[:4]
        if pool and cfg.paid and not cfg.dry_run:
            try:
                if cfg.provider == "go":
                    key = os.getenv("OPENCODE_GO_API_KEY")
                    if key:
                        analyst = GoAnalyst(clients.enter_context(go_client(key)), db, cfg)
                elif cfg.provider == "openai":
                    api = config.llm.api
                    if api.key and api.base_url:
                        client = OpenAI(api_key=api.key, base_url=api.base_url, max_retries=0, timeout=100)
                        clients.callback(client.close)
                        analyst = Analyst(client, db, cfg)
                if analyst:
                    analyst.screen(pool, profile)
                else:
                    logger.warning("No configured digest provider. Using local ranking.")
            except Exception:
                logger.warning("Analysis unavailable. Using local ranking.")
        limit = min(cfg.limit, config.executor.max_paper_num)
        if cfg.test_mode:
            limit = min(2, limit)
        picks = select([p for p in pool if p.score >= cfg.minimum], limit)
        if not picks and not (config.executor.send_empty or cfg.dry_run or cfg.test_mode):
            return
        if analyst:
            analyze(analyst, picks, profile, retriever, state)
        html = render(picks, profile, cfg)
        if cfg.dry_run or cfg.test_mode:
            target = state / "preview.html"
            target.write_text(html, encoding="utf8")
            return target
        send_email(config, html)
        with db:
            db.executemany("INSERT OR IGNORE INTO sent VALUES(?,?,?,?,?,0)", [
                (identity(p.paper.url), canonical(p.paper.title), date.today().isoformat(),
                 p.topic, p.score) for p in picks])
