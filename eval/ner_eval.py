"""NER evaluation (spec 15.1): exact-span P/R/F1 per entity type with micro, macro and weighted averages,
section-detection recall, and Cohen's κ on token-level BIO labels between annotators.

Reports performance on this dataset only; it makes no claim about generalization beyond it.
"""

from __future__ import annotations

import itertools
import json
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd
import spacy
from sklearn.metrics import cohen_kappa_score
from spacy.language import Language

from recruitbot.lexicons import load_lines
from recruitbot.nlp import get_nlp
from recruitbot.stage1_parser.entities import extract_entities, line_starts
from recruitbot.stage1_parser.headers import HeaderDetector, HeaderDictionary

from .common import DataMissingError, Run, cli, require_dir, start_run

LABELS = ["ORG", "DATE", "GPE", "PERSON", "SKILL", "DEGREE"]
GOLD = "adjudicated"

Span = tuple[int, int, str]


def load_spans(path: Path) -> list[Span]:
    out = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        obj = json.loads(line)
        if obj.get("label") not in LABELS:
            raise DataMissingError(f"{path}:{n}: label {obj.get('label')!r} not in {LABELS}")
        out.append((int(obj["start"]), int(obj["end"]), obj["label"]))
    return out


def system_output(text: str, nlp: Language, detector: HeaderDetector, gazetteer: frozenset[str]):
    lines = text.split("\n")
    sections = detector.segment(lines)
    line_section = [""] * len(lines)
    for s in sections:
        for i in range(s.start_line, s.end_line + 1):
            line_section[i] = s.canonical_name
    ents = extract_entities(nlp(text), line_starts(lines), line_section, gazetteer)
    return [(e.start_char, e.end_char, e.label) for e in ents], sections


def prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def score_spans(gold: dict[str, list[Span]], system: dict[str, list[Span]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    counts = {lbl: Counter() for lbl in LABELS}
    for doc_id, g in gold.items():
        gs, ss = set(g), set(system.get(doc_id, []))
        for lbl in LABELS:
            gl = {x for x in gs if x[2] == lbl}
            sl = {x for x in ss if x[2] == lbl}
            counts[lbl]["tp"] += len(gl & sl)
            counts[lbl]["fp"] += len(sl - gl)
            counts[lbl]["fn"] += len(gl - sl)
    rows = []
    for lbl in LABELS:
        c = counts[lbl]
        p, r, f = prf(c["tp"], c["fp"], c["fn"])
        rows.append({"label": lbl, "tp": c["tp"], "fp": c["fp"], "fn": c["fn"], "support": c["tp"] + c["fn"],
                     "precision": p, "recall": r, "f1": f})
    per = pd.DataFrame(rows)
    active = per[(per["support"] > 0) | (per["fp"] > 0)]
    tp, fp, fn = per["tp"].sum(), per["fp"].sum(), per["fn"].sum()
    mp, mr, mf = prf(int(tp), int(fp), int(fn))
    support = active["support"].sum()
    avgs = pd.DataFrame([
        {"average": "micro", "precision": mp, "recall": mr, "f1": mf},
        {"average": "macro", "precision": active["precision"].mean(), "recall": active["recall"].mean(),
         "f1": active["f1"].mean()},
        {"average": "weighted (by gold support)",
         "precision": (active["precision"] * active["support"]).sum() / support if support else 0.0,
         "recall": (active["recall"] * active["support"]).sum() / support if support else 0.0,
         "f1": (active["f1"] * active["support"]).sum() / support if support else 0.0},
    ])
    return per, avgs


def bio_labels(text: str, spans: list[Span], tokenizer) -> list[str]:
    doc = tokenizer(text)
    tags = []
    for tok in doc:
        tag = "O"
        for s, e, lbl in spans:
            if s <= tok.idx < e:
                tag = ("B-" if tok.idx == s or not tags or not tags[-1].endswith(lbl) else "I-") + lbl
                break
        tags.append(tag)
    return [t for t, tok in zip(tags, doc, strict=True) if not tok.is_space]


def inter_annotator_kappa(texts: dict[str, str], annotations: dict[str, dict[str, list[Span]]]) -> pd.DataFrame:
    tokenizer = spacy.blank("en")
    rows = []
    for a, b in itertools.combinations(sorted(annotations), 2):
        shared = sorted(set(annotations[a]) & set(annotations[b]) & set(texts))
        if not shared:
            continue
        ya, yb = [], []
        for d in shared:
            ya += bio_labels(texts[d], annotations[a][d], tokenizer)
            yb += bio_labels(texts[d], annotations[b][d], tokenizer)
        rows.append({"annotator_a": a, "annotator_b": b, "docs": len(shared), "tokens": len(ya),
                     "cohen_kappa_bio": float(cohen_kappa_score(ya, yb))})
    return pd.DataFrame(rows)


def section_recall(gold: dict[str, list[dict[str, Any]]], detected: dict[str, list]) -> dict[str, Any]:
    n = hit_line = hit_both = 0
    for doc_id, heads in gold.items():
        found = {(s.start_line, s.canonical_name) for s in detected.get(doc_id, []) if s.raw_header}
        lines = {ln for ln, _ in found}
        for h in heads:
            n += 1
            hit_line += int(h["line"]) in lines
            hit_both += (int(h["line"]), h["canonical"]) in found
    if n == 0:
        raise DataMissingError("no gold section headers found in ner_gold/sections/")
    return {"gold_headers": n, "recall_header_line": hit_line / n, "recall_header_line_and_canonical": hit_both / n}


def main(data_dir: Path, results_dir: Path, run_id: str | None = None, config: Path | None = None,
         nlp: Language | None = None) -> Path:
    run: Run = start_run("ner_eval", data_dir, results_dir, run_id, config)
    root = require_dir(Path(data_dir) / "ner_gold", "NER gold data")
    texts_dir = require_dir(root / "texts", "NER texts")
    gold_dir = require_dir(root / GOLD, "adjudicated NER gold")
    texts = {p.stem: run.track(p).read_text(encoding="utf-8") for p in sorted(texts_dir.glob("*.txt"))}
    gold = {p.stem: load_spans(run.track(p)) for p in sorted(gold_dir.glob("*.jsonl"))}
    missing = sorted(set(gold) - set(texts))
    if missing:
        raise DataMissingError(f"gold annotations without text: {missing[:5]}")
    if not gold:
        raise DataMissingError(f"no *.jsonl files in {gold_dir}")
    annotators = {}
    for d in sorted(p for p in root.iterdir() if p.is_dir() and p.name not in (GOLD, "texts", "sections")):
        annotators[d.name] = {p.stem: load_spans(run.track(p)) for p in sorted(d.glob("*.jsonl"))}
    if len(annotators) < 2:
        raise DataMissingError("Cohen's kappa needs at least two annotator folders besides 'adjudicated'")
    sec_dir = require_dir(root / "sections", "gold section headers")
    gold_sections = {p.stem: json.loads(run.track(p).read_text(encoding="utf-8"))
                     for p in sorted(sec_dir.glob("*.json"))}

    cfg = run.cfg
    nlp = nlp or get_nlp(cfg)
    detector = HeaderDetector(HeaderDictionary.from_yaml(str(cfg.path(cfg.parser.header_dictionary))),
                              cfg.parser.header_threshold, cfg.parser.header_max_tokens)
    gazetteer = frozenset(load_lines(str(cfg.path(cfg.parser.company_gazetteer))))
    system, detected = {}, {}
    for doc_id in gold:
        system[doc_id], detected[doc_id] = system_output(texts[doc_id], nlp, detector, gazetteer)
    per, avgs = score_spans(gold, system)
    run.write_csv("ner_per_label.csv", per)
    run.write_csv("ner_averages.csv", avgs)
    sec = section_recall({k: v for k, v in gold_sections.items() if k in texts}, detected)
    run.write_json("section_detection.json", sec)
    iaa = inter_annotator_kappa(texts, annotators)
    if iaa.empty:
        raise DataMissingError("no document was annotated by two annotators; Cohen's kappa cannot be computed")
    run.write_csv("inter_annotator_kappa.csv", iaa)
    run.write_text("README.md", (
        f"<!-- {run.provenance()} -->\n# NER evaluation\n\nExact-span matching on {len(gold)} documents "
        "(adjudicated gold). Micro, macro and weighted averages are reported separately and labelled. "
        "These figures describe performance on this dataset only; no claim of generalization beyond it is made.\n"))
    run.extra_models["ner_pipeline"] = f"{cfg.parser.spacy_model} + entity_ruler (skills.txt, degree_patterns.jsonl)"
    run.finish()
    return run.out


if __name__ == "__main__":
    cli(main, "NER evaluation (spec 15.1)")
