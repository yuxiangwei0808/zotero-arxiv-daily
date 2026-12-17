from datetime import datetime
import json
import sqlite3
from types import SimpleNamespace as NS

import numpy as np
import pytest

from zotero_arxiv_daily import analysis, digest
from zotero_arxiv_daily.executor import Executor
from zotero_arxiv_daily.protocol import Paper
from zotero_arxiv_daily.ranking import Pick, select, identity


@pytest.fixture
def app(config, tmp_path, monkeypatch):
    cfg = config.digest
    cfg.enabled = True
    cfg.state = str(tmp_path)
    cfg.profile = str(tmp_path / "research.json")
    with open(cfg.profile, "w") as f:
        json.dump({"topics": {"Memory": ["memory"]}, "projects": []}, f)
    config.executor.source = ["arxiv"]
    config.executor.reranker = "local"
    obj = Executor(config)
    monkeypatch.setattr(obj, "fetch_zotero_corpus", lambda: [])
    monkeypatch.setattr(obj.reranker, "get_similarity_score", lambda x,y: np.ones((len(x), len(y))))
    feed = obj.retrievers["arxiv"]
    raw = [NS(title="Memory <script>", entry_id="https://arxiv.org/abs/1v2",
              authors=[NS(name="A")], published=datetime.now(), summary="original", pdf_url=None)]
    monkeypatch.setattr(feed, "_retrieve_raw_papers", lambda: raw)
    monkeypatch.setattr(feed, "full_text", lambda _: pytest.fail("early extraction"))
    monkeypatch.setattr(digest, "OpenAI", lambda **kw: pytest.fail("unexpected client"))
    monkeypatch.setattr(digest, "send_email", lambda *args: pytest.fail("unexpected SMTP"))
    return obj


@pytest.mark.parametrize("port", [465, 587])
def test_digest_smtp(monkeypatch, port):
    from unittest.mock import MagicMock
    from zotero_arxiv_daily import utils

    smtp, secure = MagicMock(), MagicMock()
    monkeypatch.setattr(utils.smtplib, "SMTP", smtp)
    monkeypatch.setattr(utils.smtplib, "SMTP_SSL", secure)
    server = utils.digest_smtp(NS(smtp_port=port, smtp_server="smtp.example.org"))
    if port == 465:
        smtp.assert_not_called()
        assert server is secure.return_value
        assert secure.call_args.kwargs["context"].check_hostname
    else:
        secure.assert_not_called()
        assert server is smtp.return_value
        assert server.starttls.call_args.kwargs["context"].check_hostname


def test_preview(app):
    app.config.digest.paid = True
    html = digest.run_digest(app).read_text(encoding="utf8")
    assert "original" in html and "&lt;script&gt;" in html
    assert "Abstract only" in html and "original" in digest.run_digest(app).read_text(encoding="utf8")


def test_send_failure_and_dedup(app, monkeypatch):
    app.config.digest.dry_run = False
    monkeypatch.setattr(digest, "send_email", lambda *args: 1/0)
    with pytest.raises(ZeroDivisionError):
        app.run()
    sent = []
    monkeypatch.setattr(digest, "send_email", lambda c,h: sent.append(h))
    app.run()
    app.run()
    assert len(sent) == 1
    assert identity("https://arxiv.org/abs/1v2") == "1"


def test_selection():
    def item(i, lane, score):
        return Pick(Paper("arxiv", str(i), [], "", str(i)), None, "X", score, lane, "")
    pool = [item(i,"direct",.8) for i in range(20)]
    pool += [item(i,"transfer",.77) for i in (20,21)]
    pool.append(item(22,"adjacent",.2))
    chosen = select(pool + pool,12)
    assert sum(p.lane=="transfer" for p in chosen) == 2
    assert len({p.paper.title for p in chosen}) == 12
    assert all(p.score > .2 for p in chosen)


def test_sections():
    text = "Introduction\n" + "A"*1000 + "\nResults\nControls\nLimitations\nSmall N"
    assert "Small N" in analysis.excerpt(text, 90, NS(encode_ordinary=list, decode="".join))


def test_context_opt_in(config):
    p = dict(name="secret", status="writing", question="q", bottleneck="b", source="private")
    profile = dict(projects=[p])
    assert not analysis.context(profile, config.digest)
    config.digest.share_context = True
    assert "source" not in analysis.context(profile, config.digest)[0]
    profile["excluded"] = ["secret"]
    assert not analysis.context(profile, config.digest)


@pytest.fixture
def analyst(config, monkeypatch):
    monkeypatch.setattr(analysis.tiktoken,"get_encoding",lambda _: NS(encode_ordinary=list, decode=''.join))
    def parse(**kw):
        return NS(usage=NS(input_tokens=10,output_tokens=20),
                  output_parsed=analysis.Screening(papers=[]))
    return analysis.Analyst(NS(responses=NS(parse=parse)), sqlite3.connect(":memory:"), config.digest)


def test_cache_and_caps(analyst):
    ask = lambda key: analyst.ask("screen", "test", key, analysis.Screening)
    assert ask("one") == ask("one")
    assert analyst.db.execute("SELECT input,output FROM usage").fetchall() == [(10,20)]
    analyst.cfg.daily_usd = 0
    assert ask("two") is None
    analyst.cfg.daily_usd = 1
    analyst.cfg.monthly_usd = 0
    assert ask("three") is None


def test_paid_test_mode_never_sends(app, monkeypatch, analyst):
    cfg = app.config.digest
    cfg.provider = "openai"
    analyst.client.close = lambda: None
    cfg.test_mode = cfg.paid = True
    cfg.dry_run = False
    monkeypatch.setattr(digest, "OpenAI", lambda **kw: analyst.client)
    monkeypatch.setattr(analysis.Analyst, "review", lambda *args: 1/0)
    assert "original" in digest.run_digest(app).read_text(encoding="utf8")


def test_specialist_labels_need_evidence(config):
    profile = {"topics":{"Brain":["brain"],"General":["prediction"]},
               "anchors":{"Brain":["fmri"]}}
    p = Paper("arxiv","Prediction",[],"time series","1")
    encoder = NS(get_similarity_score=lambda x,y: np.array([[1.,.5]]))
    assert digest.rank([(p,None)], [], profile, encoder, config.digest)[0].topic == "General"


def test_sdk_review_and_privacy(analyst):
    import httpx
    from openai import OpenAI

    data = dict(summary="A claim", contributions=["A","B"], evidence="A comparison",
                critique="Control unknown", experiment=None,
                affiliations=[], manuscript=None, connection=None)
    def handler(request):
        payload = json.loads(request.content)
        assert "private" not in payload["input"]
        assert payload["store"] is False and payload["text"]["format"]["strict"]
        return httpx.Response(200, json=dict(
            id="resp_test", object="response", created_at=1, status="completed",
            model=payload["model"], output=[dict(type="message",id="msg_1",status="completed",
                role="assistant",content=[dict(type="output_text",annotations=[],text=json.dumps(data))])],
            usage=dict(input_tokens=800,output_tokens=100,total_tokens=900,
                       input_tokens_details=dict(cached_tokens=100, cache_write_tokens=600), output_tokens_details=dict(reasoning_tokens=0))))
    analyst.client = OpenAI(api_key="fake", http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    p = Pick(Paper("arxiv","title",[],"abstract","1",full_text="Results\nreport"), None,
             "private", .8, "direct","private")
    analyst.review(p, {"projects":[{"name":"private"}]}, "deep")
    assert p.review == data and p.basis == "Paper excerpts"
    assert analyst.db.execute("SELECT usd FROM usage").fetchone()[0] == pytest.approx(.00271)


def test_no_unknown_cost_retry(analyst):
    def timeout(**kwargs):
        raise TimeoutError
    analyst.client.responses.parse = timeout
    with pytest.raises(TimeoutError):
        analyst.ask("review", "instructions", {}, analysis.Review)
    assert analyst.db.execute("SELECT usd FROM usage").fetchone()[0] > 0


def test_invalid_scores():
    with pytest.raises(ValueError):
        analysis.RatingRow(index=0, topic="t", lane="direct", active=11, broad=3,
                           novelty=5, significance=5, inspiration=5, reason="test")
