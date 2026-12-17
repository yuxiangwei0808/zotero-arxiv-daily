from datetime import datetime
import json
import sqlite3
from types import SimpleNamespace as NS

import httpx
import numpy as np
import pytest
from openai import OpenAI

from zotero_arxiv_daily import analysis, digest, opencode
from zotero_arxiv_daily.executor import Executor
from zotero_arxiv_daily.protocol import Paper
from zotero_arxiv_daily.ranking import Pick


@pytest.fixture
def route(config, tmp_path, monkeypatch):
    cfg = config.digest
    cfg.enabled = cfg.paid = True
    cfg.dry_run = False
    cfg.state = str(tmp_path)
    cfg.profile = str(tmp_path / "profile.json")
    project = dict(name="PRIVATE", topic="TOPIC", status="writing", updated="2026-12-17",
                   priority=10, question="QUESTION", bottleneck="PRIVATE")
    (tmp_path / "profile.json").write_text(json.dumps(dict(
        topics={"TOPIC": ["memory"]}, projects=[project])))
    config.llm.api.key = "MUST_NOT_USE"
    config.executor.reranker = "local"
    obj = Executor(config)
    monkeypatch.setattr(obj, "fetch_zotero_corpus", lambda: [])
    monkeypatch.setattr(obj.reranker, "get_similarity_score", lambda x,y: np.ones((len(x), len(y))))
    feed = obj.retrievers["arxiv"]
    raw = NS(title="Memory", entry_id="https://arxiv.org/abs/1v2", authors=[NS(name="A")],
             published=datetime.now(), summary="abstract", pdf_url=None)
    monkeypatch.setattr(feed, "_retrieve_raw_papers", lambda: [raw])
    monkeypatch.setattr(feed, "full_text", lambda _: "Results\nReported public evidence")
    monkeypatch.setattr(analysis.tiktoken, "get_encoding", lambda _: NS(encode_ordinary=list, decode="".join))
    monkeypatch.setenv("OPENCODE_GO_API_KEY", "go-fake")
    monkeypatch.setenv("OPENCODE_ASTRA_API_KEY", "console-fake")
    state = NS(app=obj, cfg=cfg, calls=[], emails=[], meter=0, fail=None, conflict="Which baseline won?")
    monkeypatch.setattr(digest, "send_email", lambda _, html: state.emails.append(html))
    monkeypatch.setattr(digest, "OpenAI", lambda **kw: pytest.fail("direct OpenAI client"))

    def handle(req):
        assert req.url.host == "opencode.ai" and req.url.scheme == "https"
        if req.method == "GET":
            assert req.url.path == "/inference/go/v1/usage"
            return httpx.Response(200, json={"usage": {key: {"status":"ok", "percent":state.meter}
                                                       for key in ("rolling","weekly","monthly")}})
        body = json.loads(req.content)
        model = body["model"]
        state.calls.append(model)
        if model == "gpt-6.3-astra":
            assert cfg.astra.enabled and not cfg.test_mode
            assert req.url.path == "/inference/openai/v1/responses"
            assert req.headers["authorization"] == "Bearer console-fake"
            assert not body["store"] and body["reasoning"]["effort"] == "low"
            assert "Reported public evidence" in body["input"]
            for token in ("PRIVATE", "TOPIC", "QUESTION", "Kimi review", "MiniMax critique"):
                assert token not in body["input"]
            assert ("disputed_claim" in body["input"]) == bool(state.conflict and not cfg.share_context)
            if state.fail == "astra":
                return httpx.Response(503, json={"error":{"message":"unavailable"}})
            return httpx.Response(200, json=dict(
                id="resp_1", object="response", created_at=1, status="completed", model=model,
                output=[dict(type="message", id="msg_1", status="completed", role="assistant",
                             content=[dict(type="output_text", annotations=[], text=json.dumps(
                                 dict(verdict="Check <table>", experiment="Run control")))])],
                usage=dict(input_tokens=100, output_tokens=20, total_tokens=120,
                           input_tokens_details=dict(cached_tokens=0, cache_write_tokens=100),
                           output_tokens_details=dict(reasoning_tokens=0))))
        assert req.url.path == "/inference/go/openai/v1/chat/completions"
        assert req.headers["authorization"] == "Bearer go-fake"
        assert req.headers["x-opencode-session"]
        data = body["messages"][1]["content"]
        if not cfg.share_context:
            assert "PRIVATE" not in data and "TOPIC" not in data
        if model == "mimo-v2.6-pro":
            assert "response_format" not in body and "papers" in body["messages"][0]["content"]
            result = dict(papers=[dict(index=0, topic="TOPIC", lane="direct", active=10,
                                      broad=9, novelty=7, significance=8, inspiration=6, reason="Match")])
        else:
            name = body["response_format"]["json_schema"]["name"]
            if name == "Critique":
                instruction = body["messages"][0]["content"]
                assert "Return only JSON" in instruction
                assert json.dumps(opencode.Critique.model_json_schema()) in instruction
            if name == state.fail:
                return httpx.Response(503, json={"error":"unavailable"})
            if name == "Review":
                result = dict(summary="Kimi review", contributions=["A","B"],
                              evidence="Accuracy rose by 2.5 points. More details follow.",
                              critique="Question", experiment=None,
                              affiliations=[], manuscript=None, connection=None)
            elif name == "Critique":
                assert "Kimi review" not in data and "PRIVATE" not in data
                result = dict(evidence="Data", critique="MiniMax critique", experiment="A test")
            else:
                assert name == "Synthesis" and "MiniMax critique" in data
                result = dict(synthesis="Two perspectives", conflict=state.conflict)
        return httpx.Response(200, json=dict(
            choices=[dict(finish_reason="stop",message=dict(content=json.dumps(result)))],
            usage=dict(cost=0, prompt_tokens=50, completion_tokens=30,
                       opencode=dict(billing_source="go", allowance=.05, list_cost=.01))))
    transport = httpx.MockTransport(handle)
    monkeypatch.setattr(digest, "go_client", lambda key: httpx.Client(
        transport=transport, base_url="https://opencode.ai/inference/go/",
        headers={"Authorization":"Bearer "+key}))
    monkeypatch.setattr(opencode, "OpenAI", lambda **kw: OpenAI(
        **kw, http_client=httpx.Client(transport=transport)))
    return state


GO = ["mimo-v2.6-pro","kimi-k3.1-pro","minimax-m4","kimi-k3.1-pro"]


def test_combined_assessment_without_process_notes(route):
    route.conflict = None
    route.app.run()
    html = route.emails[0]
    assert html.count("Kimi review") == html.count("Two perspectives") == 1
    assert "The idea" in html and "Read first" not in html
    assert "Accuracy rose by 2.5 points." in html and "More details follow" not in html
    assert "MiniMax critique" not in html and "Paper excerpts" not in html
    assert "0 must read" not in html and "Scores estimate" not in html


def test_default_go_only(route):
    route.app.run()
    assert route.calls == GO
    assert "Two perspectives" in route.emails[0] and "Unresolved disagreement" in route.emails[0]


@pytest.mark.parametrize("shared", [False, True])
def test_console_escalation_private_and_cached(route, shared):
    route.cfg.share_context = shared
    route.cfg.astra.enabled = True
    route.app.run()
    assert route.calls == GO + ["gpt-6.3-astra"]
    assert "Check &lt;table&gt;" in route.emails[0]
    with sqlite3.connect(route.cfg.state+"/history.sqlite") as db:
        assert db.execute("SELECT count(*) FROM go_usage").fetchone()[0] == 4
        assert db.execute("SELECT usd FROM usage").fetchone()[0] == pytest.approx(.0018)
        db.execute("DELETE FROM sent")
    route.app.run()
    assert len(route.calls) == 5 and "Run control" in route.emails[1]


@pytest.mark.parametrize("gate", ["test","quota","budget","missing","dry"])
def test_escalation_gates(route, gate, monkeypatch):
    route.cfg.astra.enabled = True
    if gate == "quota":
        route.meter = 90
    if gate == "budget":
        route.cfg.daily_usd = 0
    if gate == "dry":
        route.cfg.dry_run = True
    if gate == "test":
        route.cfg.test_mode = True
    if gate == "missing":
        monkeypatch.delenv("OPENCODE_ASTRA_API_KEY")
    route.app.run()
    assert route.calls == dict(test=GO[:2], quota=[], budget=GO, missing=GO, dry=[])[gate]
    assert len(route.emails) == (0 if gate in ("test","dry") else 1)


@pytest.mark.parametrize("fail", ["Review","Critique","Synthesis","astra"])
def test_failures_keep_completed_work(route, fail):
    route.fail = fail
    route.cfg.astra.enabled = fail == "astra"
    route.app.run()
    html = route.emails[0]
    assert ("Original abstract" if fail == "Review" else "Kimi review") in html
    assert ("MiniMax critique" in html) == (fail in ("Synthesis","astra"))
    assert "Astra ·" not in html


def test_priority_and_daily_limit(route):
    p = Pick(Paper("arxiv","T",[],"abstract","url"), None,"Memory",.9,"direct","",
             review={"summary":"ok"}, basis="Paper excerpts")
    assert opencode.escalation(p,set()) is None
    p.high_impact = True
    assert opencode.escalation(p,set())[0] == 1
    assert opencode.escalation(p,{"Memory"})[0] == 2
    p.disagreement = True
    assert opencode.escalation(p,{"Memory"})[0] == 3
    p.basis = "Abstract only"
    assert opencode.escalation(p,{"Memory"}) is None
    analyst = analysis.Analyst(None, sqlite3.connect(":memory:"), route.cfg)
    assert analyst.reserve("astra",route.cfg.astra,100)
    assert analyst.reserve("astra",route.cfg.astra,100) is None


def test_disagreement_outranks_manuscript_and_breakthrough(route, monkeypatch):
    route.cfg.astra.enabled = True
    analyst = analysis.Analyst(None, sqlite3.connect(":memory:"), route.cfg)
    def paper(title, score, topic):
        return Pick(Paper("arxiv",title,[],"abstract","url",full_text="paper"), None,
                    topic,score,"direct","",review={"summary":"ok"},basis="Paper excerpts")
    breakthrough = paper("Breakthrough",.98,"Other")
    breakthrough.high_impact = True
    manuscript = paper("Manuscript",.87,"Writing")
    disputed = paper("Disputed",.73,"Other")
    disputed.disagreement = True
    disputed.review["conflict"] = "Disputed effect"
    selected = []
    def check(self, task, instructions, data, schema):
        selected.append(data["title"])
        return schema(verdict="Uncertain", experiment="Compare")
    monkeypatch.setattr(analysis.Analyst, "ask", check)
    profile = {"projects":[dict(name="Paper",topic="Writing",status="writing")]}
    opencode.escalate(analyst,[breakthrough,manuscript,disputed],profile)
    assert selected == ["Disputed"]
    assert "astra" not in manuscript.review and "astra" not in breakthrough.review
    opencode.escalate(analyst,[breakthrough,manuscript],profile)
    assert selected[-1] == "Manuscript"
    profile["excluded"] = ["Paper"]
    opencode.escalate(analyst,[breakthrough,manuscript],profile)
    assert selected[-1] == "Breakthrough"


def test_no_escalation_on_agreement_or_unrelated_topic(route):
    route.conflict = None
    route.cfg.astra.enabled = True
    route.cfg.share_context = False
    with open(route.cfg.profile, "w") as f:
        json.dump({"topics":{"Memory":["memory"]},"projects":[]}, f)
    route.app.run()
    assert route.calls == GO
    assert "Astra" not in route.emails[0]
