"""The agent end to end, offline: a scripted model stands in for the server.

A two-page paper: page 1 has prose, page 2 a results table and a second table printed beside it.
The scripted ingest returns models, a dataset, a training link, results (one from the side table,
one by "Ours") and a new benchmark term. The rows must pass okf-validate and okf-ground. Then a
second paper reports a different number under the same conditions, which must give a contested
row. Then ask answers with citations, --save files an Analysis row that passes both checks,
--show renders the highlight, and history lists the question.
"""

import json
import shutil
from pathlib import Path

import pytest
from fpdf import FPDF
from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from kdb_tools import ground as G
from kdb_tools import validate as V
from kdb_tools.report import Report
from kdb_tools.seed import seed_action
from kdbagent import ask, cli, history, ingest
from kdbagent import lake as KL
from kdbagent import paper as P
from kdbagent import terms as T

STARTER = Path(__file__).resolve().parents[1]
TEAM = "team-7"
ROBOTICS = "https://kdb.aegean.ai/robotics/"
DATASETS = "https://kdb.aegean.ai/datasets/"

P1 = [
    "We present OpenVLA, a 7B-parameter open-source vision-language-action model.",
    "OpenVLA is pretrained on 970k robot episodes from the Open X-Embodiment dataset.",
    "The Open X-Embodiment dataset pools data from many existing robot datasets.",
    "Octo is a transformer-based generalist robot policy.",
    "All LIBERO experiments use a simulated Franka Panda arm.",
    "We also evaluate on BridgeData V2 tasks with a real WidowX robot in our lab.",
    "LIBERO is a benchmark for lifelong robot learning.",
    "LIBERO-Long holds the long-horizon tasks of LIBERO.",
    "LIBERO-Spatial tests spatial reasoning in LIBERO.",
    "The robot picks up an object and places it in a basket.",
    "Robot manipulation covers many skills.",
    "Many datasets are collected by people who teleoperate robots.",
    "Models are pretrained on large robot datasets.",
    "A VLA model maps images and language to robot actions.",
    "Our WidowX setup is a real-world evaluation of manipulation.",
]
SECOND_QUOTE = "We re-evaluate Octo on LIBERO-Long and report a lower success rate."


def make_paper(path: Path, second: bool = False):
    pdf = FPDF(unit="pt", format="letter")
    pdf.add_page()
    pdf.set_font("Helvetica", size=10)
    lines = [SECOND_QUOTE] if second else P1
    for n, line in enumerate(lines):
        pdf.text(60, 80 + 18 * n, line)
    pdf.add_page()
    pdf.set_font("Helvetica", size=9)
    # two tables printed side by side: LIBERO on the left, WidowX on the right
    pdf.text(60, 80, "Table 1: Success rates (%) on LIBERO.")
    pdf.text(330, 80, "Table 2: WidowX real-world success (%).")
    rows = [("Method", "Spatial", "Long"), ("Octo", "78.9", "51.1" if not second else "44.0"), ("Ours", "84.7", "53.7")]
    right = [("Method", "Tasks"), ("Octo", "29.0"), ("Ours", "70.6±2.1")]
    for n, (a, b, c) in enumerate(rows):
        pdf.text(60, 100 + 14 * n, a)
        pdf.text(150, 100 + 14 * n, b)
        pdf.text(220, 100 + 14 * n, c)
    for n, (a, b) in enumerate(right):
        pdf.text(330, 100 + 14 * n, a)
        pdf.text(430, 100 + 14 * n, b)
    path.parent.mkdir(parents=True, exist_ok=True)
    pdf.output(str(path))


def scripted(*outputs):
    calls = {"n": 0}

    def respond(messages, info: AgentInfo) -> ModelResponse:
        out = outputs[min(calls["n"], len(outputs) - 1)]
        calls["n"] += 1
        if callable(out):
            return out(messages, info)
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, out)])

    return FunctionModel(respond), calls


TERM_SPEC = [
    ("tasks", "manipulation", "Robot manipulation", ["manipulation"], None, "Robot manipulation covers many skills."),
    ("tasks", "pick-and-place", "Pick and place", ["pick-place"], "manipulation",
     "The robot picks up an object and places it in a basket."),
    ("benchmarks", "libero", "LIBERO", [], None, "LIBERO is a benchmark for lifelong robot learning."),
    ("benchmarks", "libero-long", "LIBERO-Long", ["Long"], "libero", "LIBERO-Long holds the long-horizon tasks of LIBERO."),
    ("benchmarks", "libero-spatial", "LIBERO-Spatial", ["Spatial"], "libero", "LIBERO-Spatial tests spatial reasoning in LIBERO."),
    ("embodiments", "franka-panda", "Franka Emika Panda", ["Franka Panda"], None,
     "All LIBERO experiments use a simulated Franka Panda arm."),
    ("embodiments", "widowx-250", "WidowX 250", ["WidowX"], None,
     "We also evaluate on BridgeData V2 tasks with a real WidowX robot in our lab."),
    ("perturbations", "perturbation", "Perturbation", [], None, "Robot manipulation covers many skills."),
    ("models", "vision-language-action-model", "Vision-language-action model", ["VLA"], None,
     "A VLA model maps images and language to robot actions."),
]


def seed_test_ontology(ctx):
    def spec(domain, base, entries, extends=None):
        s = {"domain": domain, "base_iri": base, "title": domain.capitalize(), "description": "Test terms.",
             "papers": {"p": "2406.09246"},
             "terms": [{"slug": slug, "kind": kind, "pref_label": label, "alt_labels": alts,
                        **({"broader": [b]} if b else {}),
                        "scope": [{"text": f"{label} is a term.", "quote": {"paper": "p", "page": 1, "text": q}}]}
                       for kind, slug, label, alts, b, q in entries]}
        if extends:
            s["extends"] = extends
        return s

    for name, s in (("robotics", spec("robotics", ROBOTICS, TERM_SPEC)),
                    ("datasets", spec("datasets", DATASETS, [
                        ("collection", "human-collected", "Human-collected", ["teleoperated"], None,
                         "Many datasets are collected by people who teleoperate robots."),
                        ("collection", "pooled", "Pooled from existing datasets", ["pooled"], None,
                         "The Open X-Embodiment dataset pools data from many existing robot datasets."),
                        ("roles", "pretraining", "Pretraining", ["pre-training"], None,
                         "Models are pretrained on large robot datasets.")]))):
        report = Report("test", extra={"written": [], "terms": 0, "types": 0})
        seed_action(ctx, name, s, report)
        assert report.findings == [], report.findings


@pytest.fixture
def project(tmp_path, monkeypatch):
    root = tmp_path / "project"
    make_paper(root / "kdb" / "papers" / "2406.09246.pdf")
    make_paper(root / "kdb" / "papers" / "2405.12213.pdf", second=True)
    shutil.copyfile(STARTER / "kdb.toml.example", root / "kdb.toml")
    monkeypatch.chdir(root)
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")  # the example config names it; no request is sent
    assert cli.main(["--config", str(root / "kdb.toml"), "lake", "init", "--team", TEAM]) == 0
    ctx = KL.open_context(root / "kdb.toml", root / "kdb")
    try:
        seed_test_ontology(ctx)
    finally:
        ctx.lake.close()
    return root


def test_segments_keep_side_by_side_tables_apart(tmp_path):
    make_paper(tmp_path / "p.pdf")
    views = P.read_pdf(tmp_path / "p.pdf")
    texts = [s.text for s in views[1].segments]
    assert any(t.startswith("Ours") and "84.7" in t and "70.6" not in t for t in texts), texts
    assert any(t.startswith("Ours") and "70.6" in t for t in texts), texts
    seg = next(s for s in views[1].segments if s.text.startswith("Ours") and "84.7" in s.text)
    assert P.locate_value(views[1], seg.sid, "53.7")[0] == "53.7"
    assert "Spatial" in P.title_of(tmp_path / "p.pdf") or P.title_of(tmp_path / "p.pdf")


def seg_of(pdf: Path, page: int, start: str, has: str) -> str:
    view = P.read_pdf(pdf)[page - 1]
    return next(s.sid for s in view.segments if s.text.startswith(start) and has in s.text)


def first_paper_output(pdf: Path) -> dict:
    ours_left = seg_of(pdf, 2, "Ours", "84.7")
    octo_left = seg_of(pdf, 2, "Octo", "78.9")
    ours_right = seg_of(pdf, 2, "Ours", "70.6")
    return {
        "models": [
            {"name": "OpenVLA", "aliases": ["OpenVLA-7B"], "description": "OpenVLA is an open VLA model.",
             "introduced_here": True, "is_vla": True, "page": 1, "quote": P1[0]},
            {"name": "Octo", "description": "Octo is a generalist policy.", "page": 1, "quote": P1[3]},
        ],
        "datasets": [{"name": "Open X-Embodiment", "aliases": ["OXE"], "description": "A pooled robot dataset.",
                      "collection": ["Pooled from existing datasets"], "page": 1, "quote": P1[2]}],
        "trained_on": [{"model": "OpenVLA", "dataset": "Open X-Embodiment", "role": "Pretraining", "page": 1,
                        "quote": P1[1]}],
        "results": [
            {"model": "Ours", "segment": ours_left, "value": "53.7", "metric": "success rate (%)",
             "task": "Robot manipulation", "benchmark": "LIBERO", "suite": "LIBERO-Long",
             "embodiment": "Franka Emika Panda", "trials": 500},
            {"model": "Octo", "segment": octo_left, "value": "51.1", "metric": "success rate (%)",
             "benchmark": "LIBERO", "suite": "LIBERO-Long", "embodiment": "Franka Emika Panda"},
            {"model": "Ours", "segment": ours_right, "value": "70.6", "metric": "success rate (%)",
             "benchmark": "WidowX real-world evaluation", "embodiment": "WidowX 250"},
        ],
        "new_terms": [{"kind": "benchmarks", "label": "WidowX real-world evaluation", "page": 1, "quote": P1[14],
                       "scope": "Real-robot evaluation on a WidowX arm."}],
    }


def kdb(root, *args):
    return cli.main(["--config", str(root / "kdb.toml"), "--kdb", str(root / "kdb"), *args])


def test_ingest_ask_save_show_history(project, monkeypatch, capsys):
    pdf = project / "kdb" / "papers" / "2406.09246.pdf"
    good = first_paper_output(pdf)
    bad = json.loads(json.dumps(good))
    bad["models"][1]["quote"] = "Octo is the best model ever made."  # not on the page: must be sent back
    model, calls = scripted(bad, good, {})  # page chunk 1 (both pages), retry
    monkeypatch.setattr("kdbagent.llm.model_from", lambda server: model)
    monkeypatch.setattr("kdbagent.llm.check_usage", lambda result, est: None)  # FunctionModel reports tiny usage
    assert kdb(project, "ingest", str(pdf)) == 0, capsys.readouterr()
    out = capsys.readouterr().out
    assert "rows written" in out and "error" not in out, out

    ctx = KL.open_context(project / "kdb.toml", project / "kdb")
    try:
        con = ctx.lake.con
        titles = {t for (t,) in con.execute("SELECT title FROM models").fetchall()}
        assert titles == {"OpenVLA", "Octo"}
        assert con.execute("SELECT count(*) FROM results").fetchone()[0] == 3
        assert con.execute("SELECT count(*) FROM trained_on").fetchone()[0] == 1
        ours = con.execute("SELECT model, trials, value FROM results WHERE value = 53.7").fetchone()
        assert ours[0].endswith("models/openvla") and ours[1] == 500
        assert (project / "ontology-ext" / "robotics-ext.yaml").exists()
        assert V.validate(project / "kdb", lake=ctx.lake).findings == []
        g = G.ground(project / "kdb", lake=ctx.lake, store=ctx.store)
        assert [f for f in g.findings if f.level == "error"] == [], g.findings
    finally:
        ctx.lake.close()

    # a second paper disputes Octo's LIBERO-Long number
    pdf2 = project / "kdb" / "papers" / "2405.12213.pdf"
    octo2 = seg_of(pdf2, 2, "Octo", "44.0")
    second = {"models": [], "results": [{"model": "Octo", "segment": octo2, "value": "44.0",
                                         "metric": "success rate (%)", "benchmark": "LIBERO", "suite": "LIBERO-Long",
                                         "embodiment": "Franka Emika Panda"}]}
    model2, _ = scripted(second)
    monkeypatch.setattr("kdbagent.llm.model_from", lambda server: model2)
    assert kdb(project, "ingest", str(pdf2)) == 0
    assert "contested" in capsys.readouterr().out
    ctx = KL.open_context(project / "kdb.toml", project / "kdb")
    try:
        claim, disputed = ctx.lake.con.execute("SELECT claim, disputed_by FROM contested").fetchone()
        assert claim.endswith("#evidence/0") and len(disputed) == 1
        assert V.validate(project / "kdb", lake=ctx.lake).findings == []
        openvla = ctx.iri_base + "models/openvla"
        result_iri = ctx.lake.con.execute("SELECT iri FROM results WHERE value = 53.7").fetchone()[0]
    finally:
        ctx.lake.close()

    # ask, with a first answer whose evidence index does not exist
    answer = {"answerable": True, "claims": [
        {"text": "OpenVLA reaches 53.7% on LIBERO-Long.", "object": result_iri, "evidence": [0]},
        {"text": "OpenVLA is an open VLA model.", "object": openvla, "evidence": [0]}]}
    wrong = {"answerable": True, "claims": [dict(answer["claims"][0], evidence=[4])]}

    def search(messages, info):
        return ModelResponse(parts=[ToolCallPart("search_results", {"model": "OpenVLA", "benchmark": "LIBERO"})])

    model3, _ = scripted(search, wrong, answer)
    monkeypatch.setattr("kdbagent.llm.model_from", lambda server: model3)
    assert kdb(project, "ask", "How well does OpenVLA do on LIBERO-Long?", "--save", "--show", "--no-open") == 0
    out = capsys.readouterr().out
    assert "53.7" in out and "saved as" in out and "pass" in out, out
    assert list((project / "show").rglob("*.png"))

    refusal = {"answerable": False, "note": "The kDB has no results for GPT-5 on CALVIN."}
    model4, _ = scripted(refusal)
    monkeypatch.setattr("kdbagent.llm.model_from", lambda server: model4)
    assert kdb(project, "ask", "How does GPT-5 do on CALVIN?") == 0
    assert "does not contain" in capsys.readouterr().out
    assert kdb(project, "history") == 0
    hist = capsys.readouterr().out
    assert "refused" in hist and "answered" in hist

    ctx = KL.open_context(project / "kdb.toml", project / "kdb")
    try:
        assert ctx.lake.con.execute("SELECT count(*) FROM analyses").fetchone()[0] == 1
        assert V.validate(project / "kdb", lake=ctx.lake).findings == []
        g = G.ground(project / "kdb", lake=ctx.lake, store=ctx.store)
        assert [f for f in g.findings if f.level == "error"] == [], g.findings
    finally:
        ctx.lake.close()


def test_held_out_paper_needs_the_flag(project, capsys):
    held = project / "kdb" / "papers" / "2510.13626.pdf"
    make_paper(held)
    assert kdb(project, "ingest", str(held)) == 1
    assert "--held-out" in capsys.readouterr().err


def test_export_and_restore_after_an_ingest(project, monkeypatch, tmp_path):
    from kdb_tools.export import restore
    from kdb_tools.lake import Lake

    pdf = project / "kdb" / "papers" / "2406.09246.pdf"
    model, _ = scripted(first_paper_output(pdf))
    monkeypatch.setattr("kdbagent.llm.model_from", lambda server: model)
    monkeypatch.setattr("kdbagent.llm.check_usage", lambda result, est: None)
    assert kdb(project, "ingest", str(pdf)) == 0
    out = tmp_path / "drive"
    assert kdb(project, "export", str(out)) == 0
    [export] = list(out.iterdir())
    cfg = restore(export, tmp_path / "restored")
    lake = Lake.open(cfg)
    try:
        assert lake.con.execute("SELECT count(*) FROM results").fetchone()[0] == 3
    finally:
        lake.close()


def test_a_model_run_that_fails_is_a_clear_message(project, monkeypatch, capsys):
    from pydantic_ai.exceptions import UnexpectedModelBehavior

    def fails(*args, **kwargs):
        raise UnexpectedModelBehavior("Exceeded maximum retries (1) for output validation")

    monkeypatch.setattr(ask, "answer", fails)
    assert kdb(project, "ask", "What is OpenVLA?") == 1
    assert "the model run failed" in capsys.readouterr().err


def test_repair_moves_word_boxes_to_value_boxes(project, monkeypatch):
    import importlib.util

    from kdb_tools.actions.objects import UpsertObjects
    from kdbagent import registry as R

    pdf = project / "kdb" / "papers" / "2406.09246.pdf"
    model, _ = scripted(first_paper_output(pdf))
    monkeypatch.setattr("kdbagent.llm.model_from", lambda server: model)
    monkeypatch.setattr("kdbagent.llm.check_usage", lambda result, est: None)
    assert kdb(project, "ingest", str(pdf)) == 0
    # make the 70.6 row look like an old ingest: its bbox is the whole word "70.6±2.1"
    ctx = KL.open_context(project / "kdb.toml", project / "kdb")
    try:
        row = next(r for r in R.rows(ctx, "results") if r["value"] == 70.6)
        view = P.read_pdf(pdf)[1]
        seg = next(s for s in view.segments if "70.6" in s.text)
        word = next(w for w in seg.words if w.text.startswith("70.6"))
        ev = row["evidence"]
        ev[0]["bbox"] = [round(word.x0, 2), round(view.height - word.bottom, 2), round(word.x1, 2),
                         round(view.height - word.top, 2)]
        params = {"class_iri": R.CLASS["results"], "rows": [{"iri": row["iri"], "evidence": ev}]}
        UpsertObjects().submit(ctx, params, UpsertObjects().dry_run(ctx, params))
        g = G.ground(project / "kdb", lake=ctx.lake, store=ctx.store)
        assert any(f.rule == "ground.highlight" for f in g.findings)
    finally:
        ctx.lake.close()
    spec = importlib.util.spec_from_file_location("repair", STARTER / "scripts" / "repair_highlights.py")
    repair = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(repair)
    monkeypatch.setattr(repair, "ROOT", project)
    assert repair.main() == 0
    ctx = KL.open_context(project / "kdb.toml", project / "kdb")
    try:
        g = G.ground(project / "kdb", lake=ctx.lake, store=ctx.store)
        assert [f for f in g.findings if f.level == "error"] == [], g.findings
    finally:
        ctx.lake.close()


def test_fix_name_evidence_moves_a_name_ground_cannot_find(project, monkeypatch):
    import importlib.util

    from kdb_tools.actions.objects import UpsertObjects
    from kdbagent import registry as R

    pdf = project / "kdb" / "papers" / "2406.09246.pdf"
    out = first_paper_output(pdf)
    out["models"] = out["models"][:1]  # Octo now comes only from its table row: name-cell evidence
    model, _ = scripted(out)
    monkeypatch.setattr("kdbagent.llm.model_from", lambda server: model)
    monkeypatch.setattr("kdbagent.llm.check_usage", lambda result, est: None)
    assert kdb(project, "ingest", str(pdf)) == 0
    ctx = KL.open_context(project / "kdb.toml", project / "kdb")
    try:
        octo = next(r for r in R.rows(ctx, "models") if r["title"] == "Octo")
        ev = octo["evidence"]
        assert ev[0]["value"] == "Octo"
        ev[0]["bbox"] = [ev[0]["bbox"][0] + 300, ev[0]["bbox"][1], ev[0]["bbox"][2] + 300, ev[0]["bbox"][3]]
        params = {"class_iri": R.CLASS["models"], "rows": [{"iri": octo["iri"], "evidence": ev}]}
        UpsertObjects().submit(ctx, params, UpsertObjects().dry_run(ctx, params))
        assert any(f.rule == "ground.bbox" for f in G.ground(project / "kdb", lake=ctx.lake, store=ctx.store).findings)
    finally:
        ctx.lake.close()
    spec = importlib.util.spec_from_file_location("fixnames", STARTER / "scripts" / "fix_name_evidence.py")
    fix = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fix)
    monkeypatch.setattr(fix, "ROOT", project)
    assert fix.main() == 0
    ctx = KL.open_context(project / "kdb.toml", project / "kdb")
    try:
        g = G.ground(project / "kdb", lake=ctx.lake, store=ctx.store)
        assert [f for f in g.findings if f.level == "error"] == [], g.findings
        assert V.validate(project / "kdb", lake=ctx.lake).findings == []
    finally:
        ctx.lake.close()


def test_ask_survives_parallel_tool_calls(project, monkeypatch, capsys):
    pdf = project / "kdb" / "papers" / "2406.09246.pdf"
    model, _ = scripted(first_paper_output(pdf))
    monkeypatch.setattr("kdbagent.llm.model_from", lambda server: model)
    monkeypatch.setattr("kdbagent.llm.check_usage", lambda result, est: None)
    assert kdb(project, "ingest", str(pdf)) == 0
    capsys.readouterr()

    def many(messages, info):  # real models often call several tools in one turn
        return ModelResponse(parts=[
            ToolCallPart("search_results", {"model": "OpenVLA"}, tool_call_id="a"),
            ToolCallPart("search_results", {"model": "Octo"}, tool_call_id="b"),
            ToolCallPart("find_entities", {"name": "Open X"}, tool_call_id="c"),
            ToolCallPart("search_trained_on", {"model": "OpenVLA"}, tool_call_id="d"),
            ToolCallPart("sql", {"query": "SELECT title FROM models"}, tool_call_id="e"),
            ToolCallPart("get_evidence", {"iri": "https://data.aegean.ai/vla/team-7/models/openvla"}, tool_call_id="f")])

    answer = {"answerable": True, "claims": [{"text": "OpenVLA is an open VLA model.",
                                              "object": "https://data.aegean.ai/vla/team-7/models/openvla",
                                              "evidence": [0]}]}
    model2, _ = scripted(many, many, answer)
    monkeypatch.setattr("kdbagent.llm.model_from", lambda server: model2)
    assert kdb(project, "ask", "Compare OpenVLA and Octo.") == 0
    out = capsys.readouterr()
    assert "busy" not in out.err and "open VLA" in out.out, out


def test_running_out_of_budget_is_a_refusal(project, monkeypatch, capsys):
    from pydantic_ai.exceptions import UsageLimitExceeded

    def spent(*args, **kwargs):
        raise UsageLimitExceeded("The next request would exceed the request_limit of 12.")

    monkeypatch.setattr(ask, "answer", spent)
    assert kdb(project, "ask", "What success rate does GPT-4 reach on CALVIN?") == 0
    assert "does not contain the answer" in capsys.readouterr().out
    assert kdb(project, "history") == 0
    assert "refused" in capsys.readouterr().out
