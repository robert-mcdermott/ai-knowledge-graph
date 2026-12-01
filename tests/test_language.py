from knowledge_graph.prompts import language_instruction, system_prompt_for


def test_language_instruction_only_for_non_english():
    assert language_instruction("auto") == ""
    assert language_instruction("English") == ""
    assert language_instruction(None) == ""
    assert "Chinese" in language_instruction("Chinese")


def test_system_prompt_for_appends_language():
    plain = system_prompt_for("main_system", {"extraction": {"language": "auto"}})
    zh = system_prompt_for("main_system", {"extraction": {"language": "Chinese"}})
    assert zh.startswith(plain) and "in Chinese" in zh
    assert system_prompt_for("hub_inference_system", {}) == system_prompt_for("hub_inference_system", None)


def test_detect_language_reports_only_a_clear_non_english_text():
    import os

    from knowledge_graph.text_utils import detect_language
    samples = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "samples")
    read = lambda name: open(os.path.join(samples, name), encoding="utf-8").read()  # noqa: E731
    assert detect_language(read("la-alhambra.txt")) == "Spanish"
    assert detect_language(read("marie-curie.txt")) is None            # English is the default, not a finding
    assert detect_language("Le chat est sur la table.") is None         # too short to be sure
    french = "Le laboratoire de la ville est dans une rue qui est près du fleuve et des jardins pour les enfants. " * 6
    assert detect_language(french) == "French"


def test_a_spanish_document_is_extracted_with_a_spanish_instruction(monkeypatch):
    import os

    from knowledge_graph import main as m
    seen = []

    class Client:
        def complete(self, user, system=None):
            seen.append(system)
            return '{"triples": []}'
    monkeypatch.setattr(m.LLMClient, "from_config", classmethod(lambda cls, cfg: Client()))
    samples = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "samples")
    spanish = open(os.path.join(samples, "la-alhambra.txt"), encoding="utf-8").read()
    cfg = {"llm": {}, "chunking": {"chunk_size": 400, "overlap": 0}, "extraction": {"language": "auto"},
           "standardization": {"enabled": False}, "inference": {"enabled": False}}
    m.process_documents(cfg, [("es.txt", spanish), ("en.txt", "Alice founded Acme in 1999. " * 20)])
    assert any("Spanish" in s for s in seen) and any("Spanish" not in s for s in seen)
    seen.clear()
    m.process_documents(dict(cfg, extraction={"language": "English"}), [("es.txt", spanish)])
    assert not any("Spanish" in s for s in seen)   # an explicit setting is respected
