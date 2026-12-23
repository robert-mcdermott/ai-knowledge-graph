"""Workspace contracts across the HTTP, persistence and pipeline boundaries."""
import copy
import json

import pytest

from fakes import local_client
from knowledge_graph import main as pipeline
from knowledge_graph import server
from knowledge_graph.config import apply_defaults
from knowledge_graph.main import load_triples_from_json
from knowledge_graph.query import GraphChat
from knowledge_graph.workspace import (
    apply_document_update,
    claim_id,
    document_record,
    empty_workspace,
    load_workspace,
    save_workspace,
)

CFG = apply_defaults({'llm': {'model': 'fake', 'base_url': 'http://unused'},
                      'inference': {'enabled': False}, 'standardization': {'enabled': False},
                      'visualization': {'name_communities': False}})


def claim(name, text, subject='Alice', obj='Acme'):
    doc = document_record(name, text)
    return {'subject': subject, 'predicate': 'founded', 'object': obj,
            'document_id': doc['id'], 'document': name,
            'source': text, 'evidence': doc['passages']}


@pytest.fixture
def app(tmp_path, monkeypatch):
    ws, _ = apply_document_update(empty_workspace('Collection'), [('a.txt', 'Alice founded Acme.')],
                                  [claim('a.txt', 'Alice founded Acme.')])
    save_workspace(tmp_path / 'Collection.json', ws)

    def extract(config, documents, *args, run=None, **kwargs):
        return [claim(n, t, 'Bob', 'Beta') for n, t in documents]

    monkeypatch.setattr(pipeline, 'process_documents', extract)
    return server.create_app(copy.deepcopy(CFG), str(tmp_path))


def test_sidecars_not_listed_and_primary_reads_authoritative_corrections(app, tmp_path):
    client = local_client(app)
    assert [g['name'] for g in client.get('/api/graphs').json()['graphs']] == ['Collection']
    ws = client.get('/api/workspaces/Collection').json()
    cid = claim_id(ws['claims'][0])
    assert client.post('/api/review/Collection', json={'revision': 1, 'action': 'reject', 'claim_id': cid}).status_code == 200
    assert load_triples_from_json(tmp_path / 'Collection.json') == []
    assert '0 relationships' in client.get('/graph/Collection').text
    assert client.post('/api/review/Collection', json={'revision': 1, 'action': 'restore', 'claim_id': cid}).status_code == 409
    assert client.post('/api/review/Collection', json={'revision': 2, 'action': 'restore', 'claim_id': cid}).status_code == 200
    assert len(load_triples_from_json(tmp_path / 'Collection.json')) == 1


def test_saved_view_revision_matches_export_and_rejects_invalid_state(app, tmp_path):
    client = local_client(app)
    bad = client.post('/api/views/Collection', json={'revision': 1, 'view': {'title': 'Bad', 'state': {'hiddenTypes': 5}}})
    assert bad.status_code == 409
    response = client.post('/api/views/Collection', json={'revision': 1, 'view': {'title': 'My view', 'note': 'Useful', 'state': {'selected': 'Alice'}}})
    assert response.status_code == 200
    assert response.json()['revision'] == 2
    html = (tmp_path / 'Collection.html').read_text()
    assert '"revision": 2' in html and 'My view' in html
    assert client.post('/api/views/Collection', json={'revision': 1, 'view': {'title': 'stale'}}).status_code == 409
    assert len(client.get('/api/workspaces/Collection').json()['views']) == 1


def test_incremental_update_is_staged_and_only_applied_once(app, tmp_path):
    before = (tmp_path / 'Collection.workspace.json').read_bytes()
    job = app.state.jobs.start('', [('b.txt', 'Bob founded Beta.')], target='Collection', background=False)
    assert job.state == 'ready'
    assert (tmp_path / 'Collection.workspace.json').read_bytes() == before
    assert job.diff['added_examples'][0]['subject'] == 'Bob'
    client = local_client(app)
    assert client.post(f'/api/jobs/{job.id}/apply').status_code == 200
    assert client.post(f'/api/jobs/{job.id}/apply').status_code == 409
    ws = load_workspace(tmp_path / 'Collection.json')
    assert len(ws['claims']) == 2 and len(ws['documents']) == 2
    assert ws['revision'] == 2


def test_revision_conflict_preserves_both_review_and_staged_update(app):
    job = app.state.jobs.start('', [('b.txt', 'Bob founded Beta.')], target='Collection', background=False)
    client = local_client(app)
    assert client.post('/api/views/Collection', json={'revision': 1, 'view': {'title': 'Keep me'}}).status_code == 200
    assert client.post(f'/api/jobs/{job.id}/apply').status_code == 409
    ws = client.get('/api/workspaces/Collection').json()
    assert ws['views'][0]['title'] == 'Keep me' and len(ws['documents']) == 1
    assert job.state == 'ready'
    assert client.post(f'/api/jobs/{job.id}/cancel').status_code == 200
    assert job.state == 'cancelled' and job.pending is None


def test_preview_and_noop_never_extract(app, monkeypatch):
    monkeypatch.setattr(pipeline, 'process_documents', lambda *a, **k: pytest.fail('Unexpected extraction'))
    client = local_client(app)
    res = client.post('/api/ingest', data={'target': 'Collection', 'dry_run': 'true', 'text': 'New text'})
    assert res.status_code == 200 and res.json()['chunks'] == 1
    res = client.post('/api/ingest', data={'target': 'Collection'}, files={'files': ('a.txt', b'Alice founded Acme.', 'text/plain')})
    assert res.json()['unchanged'] is True
    assert app.state.jobs.jobs == {}


def test_removal_keeps_other_evidence_and_saved_views(app, tmp_path):
    ws = load_workspace(tmp_path / 'Collection.json')
    ws, _ = apply_document_update(ws, [('b.txt', 'Alice founded Acme.')], [claim('b.txt', 'Alice founded Acme.')])
    ws['views'] = [{'title': 'Keep this view'}]
    save_workspace(tmp_path / 'Collection.json', ws)
    job = app.state.jobs.start('', [], target='Collection', remove=['a.txt'], background=False)
    assert job.state == 'ready' and job.diff['removed_claims'] == 0
    client = local_client(app)
    assert client.post(f'/api/jobs/{job.id}/apply').status_code == 200
    ws = load_workspace(tmp_path / 'Collection.json')
    assert len(ws['claims']) == 1 and ws['claims'][0]['evidence'][0]['document'] == 'b.txt'
    assert ws['views'][0]['title'] == 'Keep this view'


def test_cross_origin_mutations_rejected(app):
    response = local_client(app).post('/api/views/Collection', json={}, headers={'Origin': 'https://unrelated.example'})
    assert response.status_code == 403


def test_chat_sessions_isolated_and_invalidated_by_review(app, monkeypatch):
    class Fake:
        def complete(self, *args):
            return 'Alice founded Acme [1].'
    monkeypatch.setattr(server, 'GraphChat', lambda triples, config: GraphChat(triples, config, client=Fake()))
    store = app.state.store
    first, second = store.chat_for('Collection', 'one'), store.chat_for('Collection', 'two')
    first.ask('Who founded Acme?')
    assert len(first.history) == 1 and second.history == []
    ws = load_workspace(store.path_for('Collection'))
    store.save('Collection', ws)
    assert store.chat_for('Collection', 'one') is not first


def test_partial_run_is_marked_and_retry_retains_strict_setting(app, monkeypatch):
    def partial(config, documents, *args, run=None, **kwargs):
        run.failures.append({'document': 'b.txt', 'chunk': 2, 'error': 'Retry me'})
        run.total, run.completed = 2, 2
        return [claim('b.txt', 'Bob founded Beta.', 'Bob', 'Beta')]
    monkeypatch.setattr(pipeline, 'process_documents', partial)
    job = app.state.jobs.start('', [('b.txt', 'Bob founded Beta.')], target='Collection', strict=True, background=False)
    client = local_client(app)
    assert client.post(f'/api/jobs/{job.id}/apply').json()['state'] == 'partial'
    ws = client.get('/api/workspaces/Collection').json()
    assert next(d for d in ws['documents'] if d['name'] == 'b.txt')['partial'] is True
    # Pause the background worker so the retry request can be inspected deterministically.
    original_start = app.state.jobs.start
    monkeypatch.setattr(app.state.jobs, 'start', lambda *args, **kwargs: original_start(*args, background=False, **kwargs))
    response = client.post(f'/api/jobs/{job.id}/retry')
    assert response.status_code == 200
    retry = list(app.state.jobs.jobs.values())[-1]
    assert retry.config['extraction']['strict_evidence'] is True
    assert retry.target == 'Collection'


def test_corrupt_workspace_is_not_a_library_card(app, tmp_path):
    (tmp_path / 'Broken.json').write_text(json.dumps([]))
    (tmp_path / 'Broken.workspace.json').write_text(json.dumps({'schema_version': 1, 'claims': [], 'documents': 42}))
    assert [g['name'] for g in local_client(app).get('/api/graphs').json()['graphs']] == ['Collection']


def test_saving_a_correction_keeps_community_names_that_still_fit(tmp_path):
    from knowledge_graph.main import carry_community_names, load_graph_meta, save_graph_meta
    from knowledge_graph.visualization import build_graph_data
    from knowledge_graph.workspace import projected_claims, set_correction

    pairs = [('Alice', 'Acme'), ('Alice', 'Bob'), ('Bob', 'Acme'), ('Zoe', 'Zenith'), ('Zoe', 'Yan'), ('Yan', 'Zenith')]
    doc = document_record('a.txt', 'Text.')
    triples = [{'subject': s, 'predicate': 'knows', 'object': o, 'document': 'a.txt', 'document_id': doc['id'],
                'evidence': doc['passages']} for s, o in pairs]
    ws, _ = apply_document_update(empty_workspace('two'), [('a.txt', 'Text.')], triples)
    path = str(tmp_path / 'two.json')
    save_workspace(path, ws)
    graph = build_graph_data(projected_claims(ws))
    for community in graph['meta']['communities']:
        community['name'] = 'Acme people' if 'Alice' in community['top'] else 'Zenith people'
    save_graph_meta(path, graph, CFG)

    store = server.GraphStore(str(tmp_path), CFG)
    ws = load_workspace(path)
    set_correction(ws, 'reject', {'claim_id': claim_id(triples[2])})
    store.save('two', ws)
    assert sorted(load_graph_meta(path)['community_names'].values()) == ['Acme people', 'Zenith people']

    # A name follows its central entities, is used once, and unmatched communities stay unnamed.
    stored = [{'id': 0, 'name': 'Old', 'top': ['a', 'b', 'c']}, {'id': 1, 'name': 'Other', 'top': ['x', 'y', 'z']}]
    fresh = [{'id': 0, 'top': ['x', 'q', 'y']}, {'id': 1, 'top': ['a', 'n', 'm']}, {'id': 2, 'top': ['b', 'a', 'k']},
             {'id': 3, 'top': ['new', 'things']}]
    assert carry_community_names(stored, fresh) == {0: 'Other', 2: 'Old'}
    assert carry_community_names(None, fresh) == {}


def test_pasted_text_can_be_named_so_a_second_passage_adds_a_document():
    assert server.documents_from_upload("First.", [], "")[0][0] == "pasted text"
    assert server.documents_from_upload("First.", [], "  Meeting notes ")[0][0] == "Meeting notes"
    assert server.documents_from_upload("First.", [], "a/b\\c")[0][0] == "a b c"   # never a path


def test_a_job_names_new_themes_and_a_correction_does_not(tmp_path, monkeypatch):
    from knowledge_graph.main import load_graph_meta
    from knowledge_graph.workspace import set_correction

    pairs = [('Alice', 'Acme'), ('Alice', 'Bob'), ('Bob', 'Acme'), ('Zoe', 'Zenith'), ('Zoe', 'Yan'), ('Yan', 'Zenith')]
    doc = document_record('a.txt', 'Text.')
    triples = [{'subject': s, 'predicate': 'knows', 'object': o, 'document': 'a.txt', 'document_id': doc['id'],
                'evidence': doc['passages']} for s, o in pairs]
    ws, _ = apply_document_update(empty_workspace('two'), [('a.txt', 'Text.')], triples)
    calls = []

    def fake_namer(config):
        def name(communities):
            calls.append([c['id'] for c in communities])
            return {c['id']: f"Theme {c['top'][0]}" for c in communities}
        return name
    monkeypatch.setattr(server, 'make_community_namer', fake_namer)
    store = server.GraphStore(str(tmp_path), CFG)
    path = str(tmp_path / 'two.json')
    store.save('two', ws, name_new_themes=True)
    assert len(calls) == 1 and len(load_graph_meta(path)['community_names']) == 2

    ws = load_workspace(path)
    set_correction(ws, 'reject', {'claim_id': claim_id(triples[2])})
    store.save('two', ws)                      # a correction keeps the names and asks the model nothing
    assert len(calls) == 1 and len(load_graph_meta(path)['community_names']) == 2
    store.save('two', load_workspace(path), name_new_themes=True)   # nothing is unnamed, so nothing is asked
    assert len(calls) == 1


def test_a_read_only_library_can_be_explored_but_not_changed(app, tmp_path):
    before = (tmp_path / 'Collection.workspace.json').read_bytes() if (tmp_path / 'Collection.workspace.json').exists() else (tmp_path / 'Collection.json').read_bytes()
    client = local_client(server.create_app(copy.deepcopy(CFG), str(tmp_path), read_only=True))
    ws = client.get('/api/workspaces/Collection').json()
    cid = claim_id(ws['claims'][0])
    for path, body in (('/api/review/Collection', {'revision': 1, 'action': 'reject', 'claim_id': cid}),
                       ('/api/views/Collection', {'revision': 1, 'view': {'title': 'v', 'state': {}}})):
        refused = client.post(path, json=body)
        assert refused.status_code == 403 and 'read-only' in refused.json()['detail']
    assert client.post('/api/ingest', data={'name': 'New', 'text': 'Carol founded Gamma.'}).status_code == 403
    page = client.get('/graph/Collection').text
    assert '"reviewEndpoint"' not in page and '"viewsEndpoint"' not in page and '"chatEndpoint"' in page
    assert 'read-only-note' in client.get('/').text and 'read-only-note' not in local_client(app).get('/').text
    after = (tmp_path / 'Collection.workspace.json').read_bytes() if (tmp_path / 'Collection.workspace.json').exists() else (tmp_path / 'Collection.json').read_bytes()
    assert before == after


def test_an_update_waiting_to_be_applied_survives_a_restart(app, tmp_path):
    job = app.state.jobs.start('', [('b.txt', 'Bob founded Beta.')], target='Collection', background=False)
    assert job.state == 'ready'
    record = json.loads((tmp_path / '.jobs' / f'{job.id}.json').read_text(encoding='utf-8'))
    assert record['state'] == 'ready' and record['pending']['claims']

    restarted = server.create_app(copy.deepcopy(CFG), str(tmp_path))
    client = local_client(restarted)
    status = client.get(f'/api/jobs/{job.id}').json()
    assert status['state'] == 'ready' and status['diff']['added'] == ['b.txt'] and status['documents'] == ['b.txt']
    assert restarted.state.jobs.active().id == job.id  # still the one job in progress
    assert client.get(f'/jobs/{job.id}').status_code == 200
    assert client.post(f'/api/jobs/{job.id}/apply').status_code == 200
    assert {t['subject'] for t in load_triples_from_json(tmp_path / 'Collection.json')} == {'Alice', 'Bob'}

    # Applied: a further restart remembers the outcome and no longer holds the text or the pending copy.
    record = json.loads((tmp_path / '.jobs' / f'{job.id}.json').read_text(encoding='utf-8'))
    assert record['state'] == 'done' and record['pending'] is None and record['documents'] == [['b.txt', '']]
    again = local_client(server.create_app(copy.deepcopy(CFG), str(tmp_path)))
    assert again.get(f'/api/jobs/{job.id}').json()['graph_url'] == '/graph/Collection'
    assert [g['name'] for g in again.get('/api/graphs').json()['graphs']] == ['Collection']  # .jobs is not a collection


def test_a_stale_pending_update_is_still_refused_after_a_restart(app, tmp_path):
    job = app.state.jobs.start('', [('b.txt', 'Bob founded Beta.')], target='Collection', background=False)
    ws = load_workspace(tmp_path / 'Collection.json')
    save_workspace(tmp_path / 'Collection.json', ws)  # the collection moved on while the server was down
    client = local_client(server.create_app(copy.deepcopy(CFG), str(tmp_path)))
    refused = client.post(f'/api/jobs/{job.id}/apply')
    assert refused.status_code == 409 and 'fresh preview' in refused.json()['detail']


def test_work_cut_short_by_a_restart_is_reported_and_can_be_retried(app, tmp_path):
    job = app.state.jobs.start('', [('b.txt', 'Bob founded Beta.')], target='Collection', background=False)
    path = tmp_path / '.jobs' / f'{job.id}.json'
    record = json.loads(path.read_text(encoding='utf-8'))
    record.update(state='running', phase='extracting', pending=None)  # as it was when the process died
    path.write_text(json.dumps(record), encoding='utf-8')
    (tmp_path / '.jobs' / 'broken.json').write_text('{not json', encoding='utf-8')
    (tmp_path / '.jobs' / 'aaaaaaaaaaaa.json').write_text(json.dumps({'id': '../x', 'name': 'x'}), encoding='utf-8')

    restarted = server.create_app(copy.deepcopy(CFG), str(tmp_path))
    client = local_client(restarted)
    assert set(restarted.state.jobs.jobs) == {job.id}  # the unreadable records are ignored
    status = client.get(f'/api/jobs/{job.id}').json()
    assert status['state'] == 'error' and 'server stopped' in status['error']
    assert restarted.state.jobs.active() is None
    retried = client.post(f'/api/jobs/{job.id}/retry')
    assert retried.status_code == 200
    new_id = retried.json()['page_url'].rsplit('/', 1)[1]
    for _ in range(100):
        if client.get(f'/api/jobs/{new_id}').json()['state'] == 'ready':
            break
        __import__('time').sleep(0.05)
    assert client.get(f'/api/jobs/{new_id}').json()['diff']['added'] == ['b.txt']


def test_a_read_only_library_keeps_no_job_records(app, tmp_path):
    server.create_app(copy.deepcopy(CFG), str(tmp_path), read_only=True)
    assert not (tmp_path / '.jobs').exists()
