# Release checklist (addendum 12.5)

Run through every item before publishing the repository or archiving a release.

## Must pass

- [ ] **No secrets in history:** `gitleaks detect --source . --log-opts="--all" --redact` reports "no leaks found"
      (and `uv run pre-commit run --all-files` passes).
- [ ] **Runtime and study data not tracked:** `git ls-files data/sessions data/eval results` lists only
      `data/sessions/.gitkeep`, `data/eval/README.md`, `data/eval/fairness/variants.yaml` and `results/.gitkeep`.
- [ ] **No real resumes in tests:** every file in `backend/tests/fixtures/` and `frontend/src/__tests__/` is synthetic
      (names start with `synthetic_`, contents invented, e-mails use `example.com`); review any new fixture by eye.
- [ ] **Lexicons and prompts included:** `git ls-files data/lexicons prompts` lists all lexicon files and every prompt,
      including `prompts/variants/`.
- [ ] **Licences:** `LICENSE` (Apache-2.0), `NOTICE`, `THIRD_PARTY_NOTICES.md` regenerated with
      `uv run python scripts/third_party_notices.py` (no "to verify" entries left, or each one resolved; its
      "Copyleft check" lists **no** copyleft-only package, and any licence-choice package is verified by hand), and
      `licenses/META_LLAMA_3_COMMUNITY_LICENSE.txt` present.
- [ ] **Attribution:** "Built with Meta Llama 3" in the README, the application footer and the paper's
      acknowledgments (`docs/PAPER_TEXT_SNIPPETS.md`).
- [ ] **Tests and coverage:** `make test` and `make coverage` pass (coverage ≥ 85 % on `backend/recruitbot` and, separately, on `eval/`).
- [ ] **Hypotheses frozen** before any confirmatory analysis is reported (`config/hypotheses.yaml`: `status: frozen`,
      `frozen_on`).
- [ ] **Version tagged:** `git tag -a vX.Y.Z -m "RecruitBot X.Y.Z"`; `CITATION.cff` `version` and `date-released`
      match the tag.
- [ ] **Placeholders replaced:** repository URL in `CITATION.cff` and `docs/PAPER_TEXT_SNIPPETS.md`.

## Optional

- [ ] Archive the tagged release on Zenodo (GitHub integration) to obtain a DOI; add the DOI to `CITATION.cff`, the
      README and the code-availability statement.
