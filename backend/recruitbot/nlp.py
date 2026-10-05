"""spaCy pipeline: en_core_web_trf + an entity_ruler placed before "ner" (spec 6.3).

SKILL patterns: one LOWER token pattern per line of data/lexicons/skills.txt (tokenized with the pipeline's
own tokenizer, so multi-word and punctuated skills such as "c++" or "ci/cd" match).
DEGREE patterns: data/lexicons/degree_patterns.jsonl.
"""

from __future__ import annotations

from functools import lru_cache

import spacy
from spacy.language import Language

from .config import AppConfig
from .lexicons import load_jsonl, load_lines


def skill_patterns(nlp: Language, skills: tuple[str, ...]) -> list[dict]:
    patterns = []
    for i, skill in enumerate(skills):
        tokens = [t for t in nlp.make_doc(skill) if not t.is_space]
        if tokens:
            patterns.append({"label": "SKILL", "pattern": [{"LOWER": t.lower_} for t in tokens],
                             "id": f"skill_{i:05d}"})
    return patterns


def build_nlp(model: str, skills_path: str, degrees_path: str) -> Language:
    nlp = spacy.load(model)
    ruler = nlp.add_pipe("entity_ruler", before="ner", config={"overwrite_ents": False, "validate": True})
    ruler.add_patterns(skill_patterns(nlp, load_lines(skills_path)) + list(load_jsonl(degrees_path)))
    return nlp


@lru_cache(maxsize=2)
def _cached(model: str, skills_path: str, degrees_path: str) -> Language:
    return build_nlp(model, skills_path, degrees_path)


def get_nlp(cfg: AppConfig) -> Language:
    return _cached(cfg.parser.spacy_model, str(cfg.path(cfg.parser.skills_lexicon)),
                   str(cfg.path(cfg.parser.degree_patterns)))
