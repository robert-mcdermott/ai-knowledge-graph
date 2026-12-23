import json
import re

import pytest

from knowledge_graph.visualization import (
    COMMUNITY_PALETTE,
    SAMPLE_TRIPLES,
    build_graph_data,
    community_color,
    visualize_knowledge_graph,
)


def embedded_data(html):
    match = re.search(r"const KG = (\{.*?\});\n</script>", html, re.DOTALL)
    assert match, "embedded KG data not found"
    return json.loads(match.group(1).replace("<\\/", "</"))


@pytest.fixture(scope="module")
def page(tmp_path_factory):
    out = tmp_path_factory.mktemp("viz") / "graph.html"
    stats = visualize_knowledge_graph(SAMPLE_TRIPLES, str(out))
    return out.read_text(encoding="utf-8"), stats


def test_stats_count_every_triple_including_parallel_edges(page):
    _, stats = page
    assert stats["edges"] == len(SAMPLE_TRIPLES)
    assert stats["inferred_edges"] == 2
    assert stats["original_edges"] == len(SAMPLE_TRIPLES) - 2
    assert stats["nodes"] == len({t["subject"] for t in SAMPLE_TRIPLES} | {t["object"] for t in SAMPLE_TRIPLES})


def test_output_is_self_contained(page):
    html, _ = page
    assert "<!DOCTYPE html>" in html
    assert re.search(r'<script[^>]+src=|<link[^>]+href="(?!data:)', html) is None  # nothing loaded from elsewhere
    assert "vis-network" in html and "@version" in html  # embedded library header


def test_embedded_data_matches_triples(page):
    html, _ = page
    data = embedded_data(html)
    assert len(data["edges"]) == len(SAMPLE_TRIPLES)
    assert all("community" in n and "degree" in n and n["color"] in COMMUNITY_PALETTE for n in data["nodes"])
    inferred = [e for e in data["edges"] if e["inferred"]]
    assert {e["method"] for e in inferred} == {"taxonomy", "transitive"}
    assert any(e.get("via") == "steam engine" for e in inferred)
    assert all(e.get("dashes") for e in inferred)
    assert sum(1 for e in data["edges"] if e["from"] == "steam engine") == 6  # parallel edges kept
    assert any("Inferred (transitive) via steam engine" in e["title"] for e in inferred)
    assert data["meta"]["stats"]["communities"] == len(data["meta"]["communities"])
    assert data["meta"]["communities"][0]["size"] >= data["meta"]["communities"][-1]["size"]


def test_title_and_ui_present(page):
    html, _ = page
    assert "<title>Knowledge Graph – " in html
    for element in ('id="search"', 'id="details"', 'id="legend"', 'id="btn-inferred"', 'id="export-png"', 'id="btn-groups"'):
        assert element in html
    assert "{{" not in html  # every placeholder rendered


def test_script_breakout_is_escaped(tmp_path):
    triples = [{"subject": "</script><script>alert(1)</script>", "predicate": "p", "object": "b"}]
    out = tmp_path / "x.html"
    visualize_knowledge_graph(triples, str(out))
    html = out.read_text(encoding="utf-8")
    assert "</script><script>alert" not in html
    assert embedded_data(html)["nodes"][0]["id"].startswith("</script>")


def test_palette_wraps_and_has_no_pure_yellow():
    assert community_color(0) == COMMUNITY_PALETTE[0]
    assert community_color(len(COMMUNITY_PALETTE)) == COMMUNITY_PALETTE[0]
    assert "#ffff33" not in COMMUNITY_PALETTE and len(set(COMMUNITY_PALETTE)) == 20


def test_communities_numbered_largest_first():
    triples = [{"subject": f"a{i}", "predicate": "p", "object": "hub"} for i in range(6)]
    triples += [{"subject": "x", "predicate": "p", "object": "y"}]
    data = build_graph_data(triples)
    by_id = {n["id"]: n["community"] for n in data["nodes"]}
    assert by_id["hub"] == 0 and by_id["x"] == by_id["y"] != 0
    assert data["meta"]["communities"][0]["top"][0] == "hub"


def test_empty_input(tmp_path):
    assert visualize_knowledge_graph([], str(tmp_path / "e.html"))["nodes"] == 0


def test_library_dir_renders_shared_library_reference(tmp_path):
    from knowledge_graph.visualization import VENDOR_FILES, ensure_library, render_html
    pages = tmp_path / "docs" / "samples"
    pages.mkdir(parents=True)
    vendor = tmp_path / "docs" / "vendor"
    data = build_graph_data(SAMPLE_TRIPLES)
    html = render_html(data, library_dir=str(vendor), page_dir=str(pages))
    assert '<script src="../vendor/vis-network.min.js"></script>' in html
    assert '<link rel="stylesheet" href="../vendor/vis-network.min.css">' in html
    assert "@version" not in html and len(html) < 200_000  # library not embedded
    assert all((vendor / name).exists() for name in VENDOR_FILES)
    assert ensure_library(str(vendor), str(pages)) == "../vendor"  # idempotent, no re-copy needed


def test_stored_community_names_skip_the_namer(tmp_path):
    from knowledge_graph.visualization import render_knowledge_graph
    calls = []
    stats, data = render_knowledge_graph(SAMPLE_TRIPLES, str(tmp_path / "g.html"), community_names={0: "Steam"},
                                         community_namer=lambda comms: calls.append(1) or {})
    assert data["meta"]["communities"][0]["name"] == "Steam" and calls == []


def test_community_partition_is_independent_of_input_order():
    import random
    triples = [{"subject": f"n{i}", "predicate": "p", "object": f"n{(i * 7 + 1) % 40}"} for i in range(120)]
    triples += [{"subject": f"m{i}", "predicate": "p", "object": f"m{(i * 3 + 1) % 25}"} for i in range(60)]
    shuffled = triples[:]
    random.Random(3).shuffle(shuffled)
    a = {n["id"]: n["community"] for n in build_graph_data(triples)["nodes"]}
    b = {n["id"]: n["community"] for n in build_graph_data(shuffled)["nodes"]}
    assert a == b


def test_source_texts_travel_with_the_page_for_the_reader(tmp_path, monkeypatch):
    import json
    import re

    from knowledge_graph import visualization as vis
    from knowledge_graph.workspace import apply_document_update, document_record, empty_workspace

    text = "Alice founded Acme. Bob joined Acme in 1999."
    doc = document_record("a.txt", text)
    claims = [{"subject": "Alice", "predicate": "founded", "object": "Acme", "document": "a.txt", "document_id": doc["id"],
               "evidence": [doc["passages"][0]]}]
    workspace, _ = apply_document_update(empty_workspace("demo"), [("a.txt", text)], claims)
    assert vis.source_texts(workspace) == [{"name": "a.txt", "text": text}]
    out = tmp_path / "g.html"
    vis.render_knowledge_graph(claims, str(out), workspace=workspace)
    html = out.read_text(encoding="utf-8")
    data = json.loads(re.search(r"const KG = (\{.*?\});\n</script>", html, re.DOTALL).group(1).replace("<\\/", "</"))
    assert data["meta"]["sourceTexts"] == [{"name": "a.txt", "text": text}]
    passage = data["edges"][0]["evidence"][0]
    assert text[passage["start"]:passage["end"]] == "Alice founded Acme."   # the offsets the reader highlights
    assert 'id="reader"' in html and "Show in the document" in html
    monkeypatch.setattr(vis, "MAX_EMBEDDED_TEXT", 10)
    assert vis.source_texts(workspace) == []                              # too large to embed: the reader is not offered


def test_claim_years_are_read_from_the_ways_dates_are_written():
    from knowledge_graph.visualization import claim_year
    cases = {"7 November 1867": 1867, "1867-11-07": 1867, "1965–1966": 1965, "between 1965 and 1966": 1965,
             "December 1898": 1898, "before 1894": 1894, "late 18th century": 1700, "mid-20th century": 1900,
             "until the 2020s": 2020, "First World War": None, "three days": None, "at its peak": None,
             "20 July": None, "about 25,400 dollars": None, "": None, None: None}
    assert {k: claim_year(k) for k in cases} == cases


def test_months_and_days_are_read_from_a_claims_date_for_the_earliest_year_only():
    from knowledge_graph.visualization import claim_date, claim_when
    cases = {"6 August 1945": (1945, 8, 6), "November 7, 1867": (1867, 11, 7), "1867-11-07": (1867, 11, 7),
             "2 de enero de 1492": (1492, 1, 2), "July 1895": (1895, 7, None), "by July 1945": (1945, 7, None),
             "between July and August 1945": (1945, 7, None), "6 and 9 August 1945": (1945, 8, 6),
             "1 May 1945 to 2 June 1945": (1945, 5, 1), "spring of 1945": (1945, 3, None), "late 1944 and early 1945": (1944, 10, None),
             # The month belongs to the later year, so the start has none.
             "1939 to August 1945": (1939, None, None), "1965–1966": (1965, None, None), "late 18th century": (1700, None, None),
             "24 July": None, "during the war": None, None: None}
    assert {k: claim_date(k) for k in cases} == cases
    assert claim_when("1945") == 1945.0 and claim_when("July 1945") == 1945.5 and claim_when("24 July") is None
    assert claim_when("6 August 1945") < claim_when("9 August 1945") < claim_when("September 1945")


def test_dated_relationships_carry_a_year_and_the_page_gets_a_timeline_span():
    triples = [{"subject": "a", "predicate": "met", "object": "b", "time": "1894"},
               {"subject": "a", "predicate": "married", "object": "b", "time": "July 1895"},
               {"subject": "a", "predicate": "knows", "object": "c"},
               {"subject": "c", "predicate": "wrote", "object": "d", "time": "during the war"}]
    data = build_graph_data(triples)
    assert [e.get("year") for e in data["edges"]] == [1894, 1895, None, None]
    assert [(e.get("when"), e.get("month")) for e in data["edges"]] == [(1894.0, None), (1895.5, 7), (None, None), (None, None)]
    assert data["meta"]["timeline"] == {"first": 1894, "last": 1895, "dated": 2, "months": 1, "days": 0}
    dated = build_graph_data([{"subject": "a", "predicate": "met", "object": "b", "time": "6 August 1945"}])
    assert (dated["edges"][0]["month"], dated["edges"][0]["day"]) == (8, 6) and dated["meta"]["timeline"]["days"] == 1
    assert build_graph_data(triples[2:])["meta"]["timeline"] == {"dated": 0}


def test_dates_become_values_on_their_entity_instead_of_nodes(tmp_path):
    def claim(s, p, o, o_type="person"):
        return {"subject": s, "predicate": p, "object": o, "subject_type": "person", "object_type": o_type}
    triples = [claim("Roosevelt", "met", "Churchill"), claim("Roosevelt", "died on", "12 April 1945", "date"),
               claim("Truman", "took office on", "12 April 1945", "date"), claim("Truman", "succeeded", "Roosevelt"),
               claim("Hermit", "was born in", "1900", "date"),          # the hermit's only claim: stays on the map
               claim("Churchill", "spoke in", "1946", "date"), {**claim("1946", "follows", "1945"), "subject_type": "date", "object_type": "date"}]
    plain = build_graph_data(triples)
    assert plain["facts"] == [] and len(plain["nodes"]) == 8  # the three people, the hermit and four dates
    data = build_graph_data(triples, dates_as_values=True)
    assert {n["id"] for n in data["nodes"]} == {"Roosevelt", "Churchill", "Truman", "Hermit", "1900", "1946", "1945"}
    assert [(f["from"], f["label"], f["to"]) for f in data["facts"]] == [
        ("Roosevelt", "died on", "12 April 1945"), ("Truman", "took office on", "12 April 1945")]
    assert [n["id"] for n in data["valueNodes"]] == ["12 April 1945"]
    assert data["meta"]["stats"]["nodes"] == 7 and data["meta"]["stats"]["edges"] == 5 and data["meta"]["stats"]["facts"] == 2
    assert {n["id"]: n["degree"] for n in data["nodes"]}["Roosevelt"] == 2
    assert sum(c["size"] for c in data["meta"]["communities"]) == 7
    # Communities are found before the dates are set aside, so stored community names still fit.
    before = {n["id"]: n["community"] for n in plain["nodes"]}
    assert all(before[n["id"]] == n["community"] for n in data["nodes"])
    # Exports still describe every claim, including the ones shown as values.
    from knowledge_graph.exports import export_graph
    paths = export_graph(triples, str(tmp_path / "g.html"), ["graphml", "cypher"], data)
    assert "12 April 1945" in open(paths[0], encoding="utf-8").read()


def test_a_large_graph_tells_the_page_to_open_with_themes_grouped():
    triples = [{"subject": "a", "predicate": "knows", "object": "b"}]
    assert build_graph_data(triples)["meta"]["groupThemesAbove"] == 300
    assert build_graph_data(triples, group_themes_above=0)["meta"]["groupThemesAbove"] == 0
    assert build_graph_data(triples, group_themes_above=-5)["meta"]["groupThemesAbove"] == 0
