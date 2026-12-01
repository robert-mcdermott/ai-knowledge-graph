import xml.etree.ElementTree as ET

import pytest

from knowledge_graph.exports import cypher_label, cypher_rel_type, export_graph, parse_formats

TRIPLES = [
    {"subject": "james watt", "predicate": "refined", "object": "steam engine", "subject_type": "person",
     "object_type": "technology", "source": "Watt refined the steam engine.", "chunk": 1, "document": "a.txt"},
    {"subject": "steam engine", "predicate": "used in", "object": "mills"},
    {"subject": "steam engine", "predicate": "is a", "object": "engine", "inferred": True, "method": "taxonomy"},
    {"subject": "james watt", "predicate": "influenced", "object": "mills", "inferred": True, "method": "transitive",
     "via": "steam engine"},
    {"subject": 'quote "name"', "predicate": "2nd-order relates to", "object": "mills"},
]


def test_parse_formats():
    assert parse_formats("graphml, Cypher,csv") == ["graphml", "cypher", "csv"]
    with pytest.raises(ValueError, match="bogus"):
        parse_formats("json,bogus")


def test_export_writes_all_formats(tmp_path):
    out = tmp_path / "graph.html"
    paths = export_graph(TRIPLES, str(out), ["json", "csv", "graphml", "cypher"])
    assert [p.rsplit(".", 1)[1] for p in paths] == ["json", "csv", "graphml", "cypher"]
    assert all((tmp_path / p.rsplit("/", 1)[-1]).exists() for p in paths)


def test_csv_has_header_and_provenance(tmp_path):
    export_graph(TRIPLES, str(tmp_path / "g.html"), ["csv"])
    lines = (tmp_path / "g.csv").read_text(encoding="utf-8").splitlines()
    assert lines[0].startswith("subject,predicate,object,subject_type,object_type,inferred,method,via,chunk,document,source")
    assert "Watt refined the steam engine." in lines[1] and lines[1].split(",")[5] == "false"
    assert any(",true,taxonomy," in line for line in lines)


def test_graphml_carries_node_and_edge_attributes(tmp_path):
    export_graph(TRIPLES, str(tmp_path / "g.html"), ["graphml"])
    root = ET.parse(tmp_path / "g.graphml").getroot()
    ns = {"g": "http://graphml.graphdrawing.org/xmlns"}
    keys = {k.get("attr.name") for k in root.findall("g:key", ns)}
    assert {"type", "community", "community_name", "degree", "predicate", "inferred", "method", "via", "source"} <= keys
    graph = root.find("g:graph", ns)
    assert len(graph.findall("g:node", ns)) == 5
    assert len(graph.findall("g:edge", ns)) == len(TRIPLES)  # parallel edges preserved


def test_cypher_is_idempotent_merge_with_labels_and_types(tmp_path):
    export_graph(TRIPLES, str(tmp_path / "g.html"), ["cypher"])
    text = (tmp_path / "g.cypher").read_text(encoding="utf-8")
    assert "CREATE CONSTRAINT" in text
    assert 'MERGE (e:Entity {name: "james watt"}) SET e:Person' in text
    assert 'MERGE (e:Entity {name: "mills"}) SET e:Entity' in text  # untyped node keeps the base label
    assert '-[r:REFINED {predicate: "refined", time: "", polarity: "", attribution: ""}]->' in text
    assert "-[r:R_2ND_ORDER_RELATES_TO " in text
    assert 'name: "quote \\"name\\""' in text  # quotes escaped
    assert 'via: "steam engine"' in text and "inferred: true" in text and "chunk: 1" in text
    assert "CREATE " not in text.replace("CREATE CONSTRAINT", "")  # everything else is MERGE


def test_label_and_rel_type_helpers():
    assert cypher_label("technology") == "Technology"
    assert cypher_label(None) == "Entity"
    assert cypher_rel_type("led to") == "LED_TO"
    assert cypher_rel_type("  ") == "RELATED_TO"


def test_obsidian_vault_has_a_note_per_entity_with_links_evidence_and_safe_file_names(tmp_path):
    from knowledge_graph.exports import note_names
    passage = {"id": "p1", "text": "Marie Curie was born  in Warsaw.", "document": "curie.txt"}
    triples = [
        {"subject": "Marie Curie", "predicate": "was born in", "object": "Warsaw", "subject_type": "person", "object_type": "place",
         "time": "1867", "evidence": [passage]},
        {"subject": "Marie Curie", "predicate": "discovered", "object": "Polonium: a new element?", "object_type": "concept"},
        {"subject": "Warsaw", "predicate": "is in", "object": "Poland", "inferred": True},
    ]
    (vault,) = export_graph(triples, str(tmp_path / "curie.html"), ["obsidian"])
    assert vault.endswith("curie-vault")
    files = {p.name for p in (tmp_path / "curie-vault").iterdir()}
    assert files == {"Marie Curie.md", "Warsaw.md", "Poland.md", "Polonium a new element.md", "Index.md"}
    curie = (tmp_path / "curie-vault" / "Marie Curie.md").read_text(encoding="utf-8")
    assert 'type: "person"' in curie and "- was born in [[Warsaw]] (1867)" in curie
    assert "    > Marie Curie was born in Warsaw. — *curie.txt*" in curie
    assert "- discovered [[Polonium a new element|Polonium: a new element?]]" in curie  # the link shows the real name
    warsaw = (tmp_path / "curie-vault" / "Warsaw.md").read_text(encoding="utf-8")
    assert "## Mentioned by" in warsaw and "- [[Marie Curie]] was born in (1867)" in warsaw
    assert "- is in [[Poland]] — *inferred*" in warsaw
    assert "[[Marie Curie]]" in (tmp_path / "curie-vault" / "Index.md").read_text(encoding="utf-8")
    # Names that differ only by case, or only by a forbidden character, get separate files.
    assert note_names(["AEC", "aec", "a/b", "a:b"]) == {"AEC": "AEC", "aec": "aec (2)", "a/b": "a b", "a:b": "a b (2)"}


def test_obsidian_notes_carry_stored_summaries(tmp_path):
    from knowledge_graph.visualization import build_graph_data
    triples = [{"subject": "Marie Curie", "predicate": "was born in", "object": "Warsaw"},
               {"subject": "Marie Curie", "predicate": "discovered", "object": "polonium"}]
    data = build_graph_data(triples)
    data["meta"]["summaries"] = {
        "entities": {"Marie Curie": {"text": "She was born in Warsaw [1] and found polonium [2].", "cites": {}, "stale": True}},
        "themes": {data["meta"]["communities"][0]["top"][0]: {"text": "A life in science [1].", "cites": {}, "stale": False}}}
    export_graph(triples, str(tmp_path / "curie.html"), ["obsidian"], data)
    note = (tmp_path / "curie-vault" / "Marie Curie.md").read_text(encoding="utf-8")
    assert "> She was born in Warsaw and found polonium." in note and "may be out of date" in note
    index = (tmp_path / "curie-vault" / "Index.md").read_text(encoding="utf-8")
    assert "> A life in science." in index and "out of date" not in index
