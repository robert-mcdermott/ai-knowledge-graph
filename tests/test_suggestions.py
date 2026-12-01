"""Merge suggestions: what is offered, what is not, and how a reviewer answers them."""
import copy

import pytest
from fastapi.testclient import TestClient

from knowledge_graph import server
from knowledge_graph.config import apply_defaults
from knowledge_graph.suggestions import suggest_merges
from knowledge_graph.workspace import (
    WorkspaceError,
    apply_document_update,
    document_record,
    empty_workspace,
    load_workspace,
    save_workspace,
    set_correction,
    validate_workspace,
)

CFG = apply_defaults({'llm': {'model': 'fake', 'base_url': 'http://unused'},
                      'inference': {'enabled': False}, 'standardization': {'enabled': False},
                      'visualization': {'name_communities': False}})
TEXT = 'A short source text.'


def workspace(*claims):
    doc = document_record('a.txt', TEXT)
    triples = [{'subject': s, 'predicate': p, 'object': o, 'document_id': doc['id'], 'document': 'a.txt',
                'source': TEXT, 'evidence': doc['passages']} for s, p, o in claims]
    return apply_document_update(empty_workspace('Collection'), [('a.txt', TEXT)], triples)[0]


def pairs(ws):
    return {frozenset((s['source'], s['target'])) for s in suggest_merges(ws)}


def test_fuller_names_spelling_variants_and_naming_claims_are_suggested():
    ws = workspace(('Los Alamos Laboratory', 'employed', 'Hans Bethe'),
                   ('Los Alamos National Laboratory', 'employed', 'Hans Bethe'),
                   ('hydrogen bomb programme', 'began in', 'January 1950'),
                   ('hydrogen bomb program', 'was ordered by', 'Truman'),
                   ('shaped charges', 'were called', 'explosive lenses'))
    found = {frozenset((s['source'], s['target'])): s for s in suggest_merges(ws)}
    assert set(found) == {frozenset(('Los Alamos Laboratory', 'Los Alamos National Laboratory')),
                          frozenset(('hydrogen bomb programme', 'hydrogen bomb program')),
                          frozenset(('shaped charges', 'explosive lenses'))}
    lab = found[frozenset(('Los Alamos Laboratory', 'Los Alamos National Laboratory'))]
    assert lab['shared'] == ['Hans Bethe'] and 'shorter form' in lab['reason']
    assert suggest_merges(ws)[0]['reason'].startswith('a claim says so')


def test_the_less_connected_name_is_the_one_that_would_be_renamed():
    ws = workspace(('US Army', 'ran', 'Manhattan Project'), ('US Army', 'built', 'Oak Ridge'),
                   ('Army', 'ran', 'Manhattan Project'))
    assert [(s['source'], s['target']) for s in suggest_merges(ws)] == [('Army', 'US Army')]


@pytest.mark.parametrize('a, b', [
    ('Apollo 1', 'Apollo 11'), ('D Reactor', 'F Reactor'), ('uranium', 'uranium-235'),
    ('Radium Institute', 'Radium Institute in Warsaw'), ('Industrial Revolution', 'Second Industrial Revolution'),
    ('Fat Man', 'Fat Man design'), ('lunar module', 'Aquarius (lunar module)'),
    ('New Mexico', 'Los Alamos, New Mexico'), ('workers', 'Black workers'),
    ('September 1942', 'September 1945'), ('thorium supplies', 'uranium supplies'),
])
def test_different_things_with_similar_names_are_not_suggested(a, b):
    assert pairs(workspace((a, 'relates to', 'X'), (b, 'concerns', 'Y'))) == set()


def test_different_types_and_related_entities_are_not_suggested():
    ws = workspace(('Curie', 'is a', 'unit'), ('Marie Curie', 'won', 'Nobel Prize'))
    ws['claims'][0]['subject_type'], ws['claims'][1]['subject_type'] = 'concept', 'person'
    assert pairs(ws) == set()
    # A claim that relates the two (other than a naming claim) means they are distinct.
    assert pairs(workspace(('Pierre Curie Institute', 'was founded by', 'Curie Institute'))) == set()


def test_merging_or_keeping_separate_removes_the_suggestion():
    ws = workspace(('US Army', 'ran', 'Manhattan Project'), ('Army', 'ran', 'Manhattan Project'))
    assert len(suggest_merges(ws)) == 1
    kept = copy.deepcopy(ws)
    set_correction(kept, 'separate', {'source': 'US Army', 'target': 'Army'})
    set_correction(kept, 'separate', {'source': 'Army', 'target': 'US Army'})
    assert kept['overrides']['separate'] == [['Army', 'US Army']] and suggest_merges(kept) == []
    validate_workspace(kept)
    merged = copy.deepcopy(ws)
    set_correction(merged, 'merge', {'source': 'Army', 'target': 'US Army'})
    assert suggest_merges(merged) == []
    with pytest.raises(WorkspaceError):
        set_correction(ws, 'separate', {'source': 'Army', 'target': 'Army'})
    with pytest.raises(WorkspaceError):
        validate_workspace({**ws, 'overrides': {'separate': ['Army']}})


def test_the_review_panel_gets_suggestions_and_remembers_a_refusal(tmp_path):
    save_workspace(tmp_path / 'Collection.json',
                   workspace(('US Army', 'ran', 'Manhattan Project'), ('Army', 'ran', 'Manhattan Project')))
    client = TestClient(server.create_app(copy.deepcopy(CFG), str(tmp_path)))
    assert '"mergeSuggestions": [{"source": "Army", "target": "US Army"' in client.get('/graph/Collection').text
    body = {'revision': 1, 'action': 'separate', 'source': 'Army', 'target': 'US Army'}
    assert client.post('/api/review/Collection', json=body).status_code == 200
    assert '"mergeSuggestions": []' in client.get('/graph/Collection').text
    assert load_workspace(tmp_path / 'Collection.json')['overrides']['separate'] == [['Army', 'US Army']]


def test_a_type_correction_applies_to_every_claim_and_can_be_undone(tmp_path):
    ws = workspace(('Apollo 11', 'landed on', 'Moon'), ('Neil Armstrong', 'commanded', 'Apollo 11'))
    for t in ws['claims']:
        t['subject_type'] = t['object_type'] = 'technology'
    set_correction(ws, 'retype', {'entity': 'Apollo 11', 'type': 'event'})
    validate_workspace(ws)
    from knowledge_graph.workspace import projected_claims
    kinds = {(t['subject'], t['subject_type']) for t in projected_claims(ws)} | \
            {(t['object'], t['object_type']) for t in projected_claims(ws)}
    assert kinds == {('Apollo 11', 'event'), ('Moon', 'technology'), ('Neil Armstrong', 'technology')}
    assert ws['claims'][0]['subject_type'] == 'technology'  # the extraction itself is untouched
    for bad in ({'entity': 'Nobody', 'type': 'event'}, {'entity': 'Apollo 11', 'type': 'spaceship'}):
        with pytest.raises(WorkspaceError):
            set_correction(ws, 'retype', bad)
    with pytest.raises(WorkspaceError):
        validate_workspace({**ws, 'overrides': {'types': {'Apollo 11': 5}}})

    save_workspace(tmp_path / 'Collection.json', ws)
    client = TestClient(server.create_app(copy.deepcopy(CFG), str(tmp_path)))
    page = client.get('/graph/Collection').text
    assert '"entityTypes": ["person"' in page and '"types": {"Apollo 11": "event"}' in page
    undo = {'revision': 1, 'action': 'retype', 'entity': 'Apollo 11', 'type': ''}
    assert client.post('/api/review/Collection', json=undo).status_code == 200
    assert load_workspace(tmp_path / 'Collection.json')['overrides']['types'] == {}
