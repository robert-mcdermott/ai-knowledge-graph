import io
import json
import re
import zipfile
from xml.etree import ElementTree

import pytest

pytest.importorskip("fastapi")
from fakes import local_client  # noqa: E402
from knowledge_graph import server as srv  # noqa: E402
from knowledge_graph.library import MAX_DRAWN, main_themes, thumbnail  # noqa: E402
from knowledge_graph.visualization import build_graph_data  # noqa: E402

TRIPLES = [
    {"subject": "james watt", "predicate": "refined", "object": "steam engine", "subject_type": "person", "object_type": "technology"},
    {"subject": "steam engine", "predicate": "powered", "object": "railways"},
    {"subject": "ada lovelace", "predicate": "wrote about", "object": "analytical engine", "subject_type": "person"},
]
CFG = {"llm": {"model": "test-model", "base_url": "http://x"}, "visualization": {"name_communities": False}}


@pytest.fixture
def folder(tmp_path):
    (tmp_path / "steam-age.json").write_text(json.dumps(TRIPLES))
    (tmp_path / "steam-age.html").write_text("<p>an older page</p>")
    return tmp_path


@pytest.fixture
def app(folder):
    return srv.create_app(CFG, str(folder))


@pytest.fixture
def client(app):
    return local_client(app)


def test_renaming_changes_the_title_and_keeps_the_address(client, folder):
    answer = client.post("/api/rename/steam-age", json={"title": "  Dampf &  Eisenbahn: 1769–1830 "})
    assert answer.status_code == 200 and answer.json()["title"] == "Dampf & Eisenbahn: 1769–1830"
    assert client.get("/api/graphs").json()["graphs"][0]["title"] == "Dampf & Eisenbahn: 1769–1830"
    page = client.get("/").text
    assert 'href="/graph/steam-age">Dampf &amp; Eisenbahn: 1769–1830</a>' in page
    assert "Dampf & Eisenbahn: 1769–1830" in client.get("/graph/steam-age").text
    assert len(json.loads((folder / "steam-age.json").read_text())) == len(TRIPLES)


def test_a_name_is_required_and_the_collection_must_exist(client):
    assert client.post("/api/rename/steam-age", json={"title": "   "}).status_code == 400
    assert client.post("/api/rename/nothing", json={"title": "X"}).status_code == 404
    assert client.post("/api/delete/nothing").status_code == 404
    assert client.post("/api/delete/..%2Fsecret").status_code == 404
    assert client.get("/api/thumbnail/nothing").status_code == 404 and client.get("/api/download/nothing").status_code == 404


def test_deleting_moves_every_file_to_the_trash_folder(client, folder):
    client.post("/api/rename/steam-age", json={"title": "Steam"})
    before = {p.name: p.read_bytes() for p in folder.glob("steam-age*")}
    assert set(before) == {"steam-age.json", "steam-age.workspace.json", "steam-age.meta.json", "steam-age.html"}
    assert client.post("/api/delete/steam-age").status_code == 200
    assert client.get("/api/graphs").json()["graphs"] == [] and not list(folder.glob("steam-age*"))
    assert client.get("/graph/steam-age").status_code == 404
    trashed = list((folder / ".trash").iterdir())
    assert len(trashed) == 1 and {p.name: p.read_bytes() for p in trashed[0].iterdir()} == before
    # Putting the files back by hand restores the collection, and a second deletion does not overwrite the first.
    for name, data in before.items():
        (folder / name).write_bytes(data)
    assert client.get("/graph/steam-age").status_code == 200
    assert client.post("/api/delete/steam-age").status_code == 200
    assert len(list((folder / ".trash").iterdir())) == 2


def test_a_collection_being_updated_is_not_renamed_or_deleted(app, client, folder):
    class Job:
        name, state, id = "steam-age", "ready", "0" * 12
    app.state.jobs.jobs["0" * 12] = Job()
    for call in (client.post("/api/rename/steam-age", json={"title": "X"}), client.post("/api/delete/steam-age")):
        assert call.status_code == 409 and "in progress" in call.json()["detail"]
    assert (folder / "steam-age.json").exists()


def test_a_download_holds_an_offline_page_and_the_data(client, folder):
    client.post("/api/rename/steam-age", json={"title": "Steam"})
    answer = client.get("/api/download/steam-age")
    assert answer.headers["content-type"] == "application/zip" and 'filename="steam-age.zip"' in answer.headers["content-disposition"]
    files = zipfile.ZipFile(io.BytesIO(answer.content))
    assert set(files.namelist()) == {f"steam-age/steam-age.{end}" for end in ("html", "json", "workspace.json", "meta.json")}
    page = files.read("steam-age/steam-age.html").decode()
    assert '"/api/' not in page and '"libraryUrl"' not in page and "older page" not in page
    assert files.read("steam-age/steam-age.json") == (folder / "steam-age.json").read_bytes()


def test_a_read_only_library_offers_only_the_download(folder):
    client = local_client(srv.create_app(CFG, str(folder), read_only=True))
    page = client.get("/").text
    assert 'data-do="download"' in page
    assert not any(f'data-do="{act}"' in page for act in ("add", "rename", "delete")) and 'id="new"' not in page and "<dialog" not in page
    assert client.post("/api/rename/steam-age", json={"title": "X"}).status_code == 403
    assert client.post("/api/delete/steam-age").status_code == 403 and (folder / "steam-age.json").exists()
    assert client.get("/api/download/steam-age").status_code == 200


def test_cards_show_themes_in_the_colours_of_the_graph_page(client, folder):
    page = client.get("/").text
    shown = build_graph_data(TRIPLES)["meta"]["communities"]
    assert [t["color"] for t in main_themes(TRIPLES, {})] == [c["color"] for c in shown][:3]
    assert main_themes(TRIPLES, {0: "Steam power"})[0]["name"] == "Steam power" and "Around Steam Engine" in page
    drawing = client.get(re.search(r'src="(/api/thumbnail/[^"]+)"', page).group(1))
    assert drawing.headers["content-type"].startswith("image/svg+xml") and ElementTree.fromstring(drawing.text) is not None


def test_a_drawing_is_small_repeatable_and_safe():
    many = [{"subject": "hub <b>", "predicate": "knows", "object": f'"n{i}" & co'} for i in range(300)]
    first = thumbnail(many)
    assert first == thumbnail(list(reversed(many)))
    marks = [e for e in ElementTree.fromstring(first) if not e.tag.endswith("path")]
    assert len(marks) == MAX_DRAWN and "hub" not in first
    for triples in ([], many[:1], [{"subject": "a", "predicate": "is", "object": "a"}]):
        assert ElementTree.fromstring(thumbnail(triples)) is not None
    assert main_themes([], {}) == []


def test_every_page_has_a_tab_icon_and_no_nameless_buttons(client):
    for page in (client.get("/").text, client.get("/graph/steam-age").text):
        assert '<link rel="icon" href="data:image/svg+xml,' in page
        markup = re.sub(r"<script.*?</script>|<style.*?</style>", "", page, flags=re.DOTALL)
        for attributes, inside in re.findall(r"<button([^>]*)>(.*?)</button>", markup, re.DOTALL):
            words = re.sub(r"<[^>]+>|\s", "", inside)
            assert words or "aria-label" in attributes or "title=" in attributes, attributes
