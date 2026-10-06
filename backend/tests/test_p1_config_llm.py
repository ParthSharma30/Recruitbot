"""Phase P1: config loader, schemas, prompt registry, LLM client retry/failure paths, call logging."""

from __future__ import annotations

import hashlib

import pytest
from pydantic import BaseModel, ValidationError

from recruitbot.config import AppConfig, load_config
from recruitbot.llm.base import CloudNotPermittedError, LLMUnavailableError
from recruitbot.llm.client import LLMClient
from recruitbot.llm.factory import build_provider, cloud_available
from recruitbot.llm.json_utils import parse_json_object, strip_code_fences, strip_scratchpad
from recruitbot.llm.ollama import OllamaProvider
from recruitbot.llm.prompts import PromptRegistry
from recruitbot.schemas import ATSResult, Entity
from synthetic_helpers import SyntheticScriptedProvider, unavailable

PLACEHOLDER_KEY = "placeholder-not-a-key"  # pragma: allowlist secret


class Word(BaseModel):
    word: str


# ---------------------------------------------------------------- config


def test_config_has_spec_section4_values(cfg: AppConfig):
    m = cfg.matcher
    assert (m.alpha, m.lambda_, m.beta, m.tau) == (0.7, 0.1, 0.3, 0.40)
    assert m.req_signal_tokens == ["must", "required", "essential"]
    assert m.min_clause_tokens == 4 and m.clip_negative_similarity is True and m.include_projects is False
    assert cfg.parser.header_threshold == 85 and cfg.parser.min_text_chars_for_valid_pdf == 200
    assert cfg.ats.category_weights == {"formatting": 0.25, "keyword": 0.30, "achievement": 0.25,
                                        "language": 0.20}
    assert cfg.ats.mu_v == 8
    assert tuple(cfg.ats.sentence_length_range) == (8, 30)
    assert tuple(cfg.ats.readability_fre_range) == (30, 70)
    assert cfg.cri.gamma == 0.55 and cfg.cri.high_readiness_threshold == 0.75
    iv = cfg.interview
    assert (iv.delta, iv.memory_window_turns, iv.max_followups_per_question, iv.main_questions_per_session) == (
        0.15, 8, 1, 8)
    assert iv.pool_sizes.model_dump() == {"technical_max": 6, "behavioral_min": 2, "behavioral_max": 4,
                                          "situational": 3}
    assert iv.pool_rotation == ["technical", "behavioral", "situational"]
    assert cfg.feedback.scs_weights == {"situation": 0.15, "task": 0.20, "action": 0.40, "result": 0.25}
    assert cfg.feedback.bertscore.model_dump() == {"model_type": "roberta-large", "lang": "en",
                                                   "rescale_with_baseline": False, "idf": False}
    assert cfg.llm.ollama_model == "llama3:8b-instruct-q4_K_M"
    assert cfg.llm.openai_model == "gpt-4o-2024-08-06"
    assert (cfg.llm.seed, cfg.llm.temperature_scoring, cfg.llm.temperature_generation) == (42, 0.0, 0.7)
    assert cfg.llm.num_ctx == 8192 and cfg.llm.json_retry_attempts == 2
    assert cfg.privacy.allow_cloud_default is False and cfg.privacy.store_original_uploads is False
    assert cfg.privacy.session_retention_days == 30
    assert cfg.reproducibility.global_seed == 12345 and cfg.reproducibility.bootstrap_resamples == 10000


def test_config_hash_is_file_sha256(cfg: AppConfig, repo_root):
    expected = hashlib.sha256((repo_root / "config" / "default.yaml").read_bytes()).hexdigest()
    assert cfg.config_hash == expected


def test_config_rejects_unknown_keys(tmp_path, repo_root):
    text = (repo_root / "config" / "default.yaml").read_text(encoding="utf-8")
    bad = tmp_path / "bad.yaml"
    bad.write_text(text.replace("  alpha: 0.7", "  alpha: 0.7\n  alpah: 0.7"), encoding="utf-8")
    with pytest.raises(ValidationError):
        load_config(bad)


def test_config_overrides_change_value_and_hash(cfg: AppConfig):
    over = load_config(overrides={"matcher": {"alpha": 0.5}})
    assert over.matcher.alpha == 0.5 and over.matcher.beta == cfg.matcher.beta
    assert over.config_hash != cfg.config_hash


def test_config_env_override_for_ollama_url(monkeypatch):
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:12345")
    assert load_config().llm.ollama_base_url == "http://127.0.0.1:12345"


def test_schema_rejects_bad_label():
    with pytest.raises(ValidationError):
        Entity(text="x", label="PRODUCT", start_char=0, end_char=1, section="skills", source="spacy_ner")


def test_ats_result_requires_18_criteria():
    with pytest.raises(ValidationError):
        ATSResult(A=0, kappa=0, criteria=[], category_subtotals={}, llm_explanations_valid=False,
                  llm_advice_status="x", CRI=0, readiness_label="not_high",
                  keywords={"K_JD": [], "K_res": [], "matched": []})


# ---------------------------------------------------------------- json utils


def test_strip_scratchpad_and_fences():
    raw = '<scratchpad>think {not json}</scratchpad>\n```json\n{"a": 1}\n```'
    assert strip_scratchpad(raw).startswith("```json")
    assert parse_json_object(raw) == {"a": 1}
    assert strip_code_fences('```\n{"b": 2}\n```') == '{"b": 2}'


def test_unclosed_scratchpad_runs_to_end():
    assert strip_scratchpad('{"a": 1} <scratchpad> trailing thoughts') == '{"a": 1}'


def test_parse_json_with_surrounding_sentence():
    assert parse_json_object('Here you go: {"a": [1, 2]} hope that helps') == {"a": [1, 2]}


def test_parse_json_accepts_raw_newlines_inside_strings():
    # Llama 3 often emits literal line breaks inside JSON string values (seen in the P8 end-to-end run).
    raw = '{"reference_answer": "First line.\nSecond line."}'  # a literal newline inside the JSON string
    assert "\n" in raw
    assert parse_json_object(raw) == {"reference_answer": "First line.\nSecond line."}


def test_parse_json_failure_raises():
    with pytest.raises(ValueError):
        parse_json_object("no json here")
    with pytest.raises(ValueError):
        parse_json_object("{broken: json}")


# ---------------------------------------------------------------- prompt registry


def test_registry_hash_and_render(test_registry: PromptRegistry, fixtures_dir):
    prompt, rendered = test_registry.render("synthetic_echo", {"word": "kite"})
    assert rendered == 'Return the JSON object {"word": "kite"} and nothing else.'
    expected = hashlib.sha256((fixtures_dir / "prompts" / "synthetic_echo.txt").read_bytes()).hexdigest()
    assert prompt.sha256 == expected


def test_registry_strict_undefined(test_registry: PromptRegistry):
    with pytest.raises(Exception, match="word"):
        test_registry.render("synthetic_echo", {})


def test_registry_unknown_and_ambiguous_prompt(test_registry: PromptRegistry, tmp_path):
    with pytest.raises(KeyError):
        test_registry.get("does_not_exist")
    (tmp_path / "dup.txt").write_text("a", encoding="utf-8")
    (tmp_path / "dup.jinja").write_text("b", encoding="utf-8")
    with pytest.raises(KeyError, match="ambiguous"):
        PromptRegistry(tmp_path).get("dup")


def test_registry_missing_dir(tmp_path):
    with pytest.raises(FileNotFoundError):
        PromptRegistry(tmp_path / "nope")


def test_production_prompts_dir_has_retry_prompt(cfg: AppConfig):
    reg = PromptRegistry(cfg.path(cfg.llm.prompts_dir))
    assert "_retry_invalid_output" in reg.all_hashes()


# ---------------------------------------------------------------- client: success, retry, failure


def _client(provider, registry, logger, retries=2):
    return LLMClient(provider, registry, logger, retry_attempts=retries, context={"session_id": "s1"})


def test_generate_valid_first_attempt(test_registry, call_logger):
    prov = SyntheticScriptedProvider(['<scratchpad>easy</scratchpad>{"word": "kite"}'])
    resp = _client(prov, test_registry, call_logger).generate("synthetic_echo", {"word": "kite"}, 0.0,
                                                               json_schema=Word)
    assert resp.ok and resp.parsed == Word(word="kite") and resp.attempts == 1 and resp.first_attempt_valid
    log = call_logger.read()
    assert len(log) == 1
    entry = log[0]
    assert entry["validation_status"] == "valid" and entry["session_id"] == "s1"
    assert entry["raw_response"].startswith("<scratchpad>")  # raw response (with scratchpad) is stored
    assert entry["parsed_output"] == {"word": "kite"}
    for key in ["prompt_id", "prompt_sha256", "rendered_prompt", "model", "params", "latency_ms"]:
        assert key in entry


def test_generate_retries_with_error_appended(test_registry, call_logger):
    prov = SyntheticScriptedProvider(["not json at all", '{"wrong": 1}', '{"word": "kite"}'])
    resp = _client(prov, test_registry, call_logger).generate("synthetic_echo", {"word": "kite"}, 0.0,
                                                               json_schema=Word)
    assert resp.ok and resp.attempts == 3 and not resp.first_attempt_valid
    assert "INVALID: response is not valid JSON" in prov.prompts[1]
    assert "PREVIOUS: not json at all" in prov.prompts[1]
    assert "schema validation failed" in prov.prompts[2]
    log = call_logger.read()
    statuses = [e["validation_status"] for e in log]
    assert statuses[0].startswith("invalid") and statuses[1].startswith("invalid") and statuses[2] == "valid"
    assert log[0]["retry_prompt_sha256"] is None and log[1]["retry_prompt_sha256"]


def test_generate_structured_failure_after_retries(test_registry, call_logger):
    prov = SyntheticScriptedProvider(["x", "y", "z"])
    resp = _client(prov, test_registry, call_logger).generate("synthetic_echo", {"word": "kite"}, 0.0,
                                                               json_schema=Word)
    assert not resp.ok and resp.parsed is None and resp.attempts == 3
    assert "invalid after 3 attempts" in resp.error
    assert len(call_logger.read()) == 3


def test_generate_custom_validator_rejection(test_registry, call_logger):
    def no_kite(w: Word) -> Word:
        if w.word == "kite":
            raise ValueError("kite is not allowed")
        return w

    prov = SyntheticScriptedProvider(['{"word": "kite"}', '{"word": "owl"}'])
    resp = _client(prov, test_registry, call_logger).generate("synthetic_echo", {"word": "kite"}, 0.0,
                                                               json_schema=Word, validator=no_kite)
    assert resp.ok and resp.parsed.word == "owl"
    assert "kite is not allowed" in prov.prompts[1]


def test_generate_provider_unavailable_is_structured_failure(test_registry, call_logger):
    prov = SyntheticScriptedProvider([unavailable()])
    resp = _client(prov, test_registry, call_logger).generate("synthetic_echo", {"word": "kite"}, 0.0,
                                                               json_schema=Word)
    assert not resp.ok and resp.parsed is None and resp.error.startswith("provider_error")
    assert call_logger.read()[0]["validation_status"].startswith("provider_error")


def test_generate_text_mode_and_temperature_passthrough(test_registry, call_logger):
    prov = SyntheticScriptedProvider(["<scratchpad>hmm</scratchpad>plain answer"])
    resp = _client(prov, test_registry, call_logger).generate("synthetic_echo", {"word": "a"}, 0.7)
    assert resp.ok and resp.parsed == "plain answer" and prov.temperatures == [0.7]


def test_generate_text_mode_empty_is_invalid(test_registry, call_logger):
    prov = SyntheticScriptedProvider(["<scratchpad>only thoughts</scratchpad>", "", "  "])
    resp = _client(prov, test_registry, call_logger).generate("synthetic_echo", {"word": "a"}, 0.0)
    assert not resp.ok


def test_complete_rendered_logs_and_validates(test_registry, call_logger):
    prov = SyntheticScriptedProvider(["What did you do?", "bad"])
    client = _client(prov, test_registry, call_logger)
    _, value = client.complete_rendered("conv", "abc", "prompt text", 0.7, validator=None)
    assert value == "What did you do?"

    def must_end_q(t: str) -> str:
        if not t.endswith("?"):
            raise ValueError("must end with ?")
        return t

    with pytest.raises(ValueError):
        client.complete_rendered("conv", "abc", "prompt text", 0.7, validator=must_end_q)
    assert [e["validation_status"] for e in call_logger.read()] == ["valid", "invalid: must end with ?"]


def test_complete_rendered_provider_error(test_registry, call_logger):
    client = _client(SyntheticScriptedProvider([unavailable()]), test_registry, call_logger)
    with pytest.raises(LLMUnavailableError):
        client.complete_rendered("conv", "abc", "p", 0.0, validator=None)


# ---------------------------------------------------------------- provider selection (local by default)


def test_factory_local_by_default(cfg, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", PLACEHOLDER_KEY)
    prov = build_provider(cfg, allow_cloud=False)
    assert isinstance(prov, OllamaProvider)
    assert prov.seed == 42 and prov.num_ctx == 8192


def test_factory_cloud_requires_key(cfg, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert cloud_available() is False
    with pytest.raises(CloudNotPermittedError):
        build_provider(cfg, allow_cloud=True)


def test_factory_cloud_with_key_and_opt_in(cfg, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", PLACEHOLDER_KEY)
    prov = build_provider(cfg, allow_cloud=True)
    assert prov.name == "openai" and prov.model == "gpt-4o-2024-08-06" and prov.seed == 42
    assert prov.identity()["model"] == "gpt-4o-2024-08-06"


def test_openai_provider_passes_seed_and_records_fingerprint(cfg, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", PLACEHOLDER_KEY)
    prov = build_provider(cfg, allow_cloud=True)
    captured = {}

    class _Msg:
        content = "hello"

    class _Choice:
        message = _Msg()

    class _Resp:
        choices = [_Choice()]
        model = "gpt-4o-2024-08-06"
        system_fingerprint = "fp_synthetic"

    def create(**kwargs):
        captured.update(kwargs)
        return _Resp()

    monkeypatch.setattr(prov._client.chat.completions, "create", create)
    out = prov.complete("hi", 0.0)
    assert captured["seed"] == 42 and captured["temperature"] == 0.0
    assert captured["model"] == "gpt-4o-2024-08-06"
    assert out.metadata["system_fingerprint"] == "fp_synthetic"
    assert prov.identity()["system_fingerprint"] == "fp_synthetic"


def test_factory_refuses_cloud_config_without_opt_in():
    over = load_config(overrides={"llm": {"provider": "openai"}})
    with pytest.raises(CloudNotPermittedError):
        build_provider(over, allow_cloud=False)


def test_ollama_options_payload(monkeypatch):
    captured = {}

    class _Resp:
        def raise_for_status(self):
            pass

        def json(self):
            return {"message": {"content": "{}"}, "eval_count": 1}

    def fake_post(url, json, timeout):
        captured.update(url=url, json=json)
        return _Resp()

    import recruitbot.llm.ollama as mod

    monkeypatch.setattr(mod.httpx, "post", fake_post)
    prov = OllamaProvider("http://127.0.0.1:1", "m:tag", 42, 8192, 5)
    monkeypatch.setattr(prov, "model_digest", lambda: "sha256:deadbeef")
    out = prov.complete("hi", 0.0)
    assert captured["url"].endswith("/api/chat")
    assert captured["json"]["options"] == {"temperature": 0.0, "seed": 42, "num_ctx": 8192}
    assert captured["json"]["stream"] is False
    assert out.metadata["digest"] == "sha256:deadbeef"


def test_ollama_bad_body_raises(monkeypatch):
    class _Resp:
        def raise_for_status(self):
            pass

        def json(self):
            return {"unexpected": True}

    import recruitbot.llm.ollama as mod

    monkeypatch.setattr(mod.httpx, "post", lambda url, json, timeout: _Resp())
    prov = OllamaProvider("http://127.0.0.1:1", "m:tag", 42, 8192, 5)
    with pytest.raises(LLMUnavailableError):
        prov.complete("hi", 0.0)


def _status_responses(codes):
    """Synthetic httpx responses: one per call, with the given HTTP status codes (200 = a valid chat reply)."""
    import httpx

    req = httpx.Request("POST", "http://127.0.0.1:1/api/chat")
    seq = [httpx.Response(c, json={"message": {"content": "ok"}} if c == 200 else {"error": "runner"}, request=req)
           for c in codes]
    calls = []

    def fake_post(url, json, timeout):
        calls.append(url)
        return seq[len(calls) - 1]
    return fake_post, calls


@pytest.mark.parametrize("codes, ok, n_calls", [
    ([500, 200], True, 2),   # Ollama runner crashed once (observed: exit status 0xc0000409): one retry succeeds
    ([500, 503], False, 2),  # still failing after the single retry: structured failure, never a third call
    ([404], False, 1),       # client errors are never retried
    ([200], True, 1),
])
def test_ollama_retries_once_after_a_server_error(monkeypatch, codes, ok, n_calls):
    import recruitbot.llm.ollama as mod

    fake_post, calls = _status_responses(codes)
    monkeypatch.setattr(mod.httpx, "post", fake_post)
    monkeypatch.setattr(mod, "RETRY_WAIT_S", 0.0)
    prov = OllamaProvider("http://127.0.0.1:1", "m:tag", 42, 8192, 5)
    monkeypatch.setattr(prov, "model_digest", lambda: "sha256:deadbeef")
    if ok:
        out = prov.complete("hi", 0.0)
        assert out.text == "ok" and out.metadata["server_error_retries"] == n_calls - 1
    else:
        with pytest.raises(LLMUnavailableError, match="HTTPStatusError"):
            prov.complete("hi", 0.0)
    assert len(calls) == n_calls


def test_ollama_unreachable_raises():
    prov = OllamaProvider("http://127.0.0.1:9", "m", 42, 8192, 2)
    with pytest.raises(LLMUnavailableError):
        prov.complete("hi", 0.0)
    assert prov.health()["reachable"] is False
    assert prov.model_digest() is None


# ---------------------------------------------------------------- real Ollama round-trip


class Status(BaseModel):
    status: str


@pytest.mark.ollama
def test_ollama_round_trip(cfg, test_registry, call_logger):
    prov = build_provider(cfg, allow_cloud=False)
    health = prov.health()
    assert health["reachable"] and health["model_pulled"], health
    client = LLMClient(prov, test_registry, call_logger, retry_attempts=cfg.llm.json_retry_attempts)
    resp = client.generate("synthetic_roundtrip", {}, cfg.llm.temperature_scoring, json_schema=Status)
    assert resp.ok, resp.error
    assert resp.parsed.status == "ok"
    entry = call_logger.read()[-1]
    assert entry["provider_metadata"]["digest"] == health["digest"]
    assert entry["params"]["options"] == {"temperature": 0.0, "seed": 42, "num_ctx": 8192}
    assert prov.identity()["digest"] == health["digest"]
