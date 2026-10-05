"""Entity pass (spec 6.3)."""

from __future__ import annotations

from bisect import bisect_right

from spacy.tokens import Doc

from ..schemas import Entity

NATIVE_LABELS = {"ORG": "ORG", "DATE": "DATE", "GPE": "GPE", "PERSON": "PERSON", "LOC": "GPE"}
RULER_LABELS = {"SKILL", "DEGREE"}


def line_starts(lines: list[str]) -> list[int]:
    starts, pos = [], 0
    for line in lines:
        starts.append(pos)
        pos += len(line) + 1  # "\n"
    return starts


def line_of(char: int, starts: list[int]) -> int:
    return max(0, bisect_right(starts, char) - 1)


def extract_entities(doc: Doc, starts: list[int], line_section: list[str], gazetteer: frozenset[str]) -> list[Entity]:
    """Keep ORG/DATE/GPE/PERSON (LOC -> GPE) from the NER and SKILL/DEGREE from the entity_ruler; discard
    everything else. A GPE inside an experience section whose lower-cased text is in the company gazetteer
    is relabelled ORG with source=gazetteer_promotion."""
    out: list[Entity] = []
    for ent in doc.ents:
        label = ent.label_
        if label in RULER_LABELS:
            source = "entity_ruler"
        elif label in NATIVE_LABELS:
            label, source = NATIVE_LABELS[label], "spacy_ner"
        else:
            continue
        # trim whitespace tokens the NER sometimes includes at a span edge (e.g. a trailing newline)
        raw = ent.text
        start = ent.start_char + (len(raw) - len(raw.lstrip()))
        end = ent.end_char - (len(raw) - len(raw.rstrip()))
        text = raw.strip()
        if not text:
            continue
        section = line_section[line_of(start, starts)] if line_section else ""
        if label == "GPE" and section == "experience" and text.lower().strip(" .,") in gazetteer:
            label, source = "ORG", "gazetteer_promotion"
        out.append(Entity(text=text, label=label, start_char=start, end_char=end,
                          section=section, source=source))
    return out
