# Third-party notices

RecruitBot's own code is licensed under the Apache License 2.0 (see `LICENSE`). It uses the third-party models and
packages below, which keep their own licences. Every licence here was read from local metadata at the pinned version
or revision by `scripts/third_party_notices.py` (re-run it after any dependency change); entries that could not be
verified offline are marked **to verify**.

**Built with Meta Llama 3.** Meta Llama 3 is licensed under the Meta Llama 3 Community License, Copyright © Meta
Platforms, Inc. All Rights Reserved. RecruitBot does not redistribute the Llama 3 weights; users obtain them through
Ollama under that licence. A copy of the licence text, as served by Ollama for the pinned tag, is in
`licenses/META_LLAMA_3_COMMUNITY_LICENSE.txt`; use must also follow Meta's Llama 3 Acceptable Use Policy.

## Models

| Component | Version / revision | Licence | Licence text | Verified from |
|---|---|---|---|---|
| Llama 3 8B Instruct (Ollama) | `llama3:8b-instruct-q4_K_M` digest `9b8f3f3385bff477…` | Meta Llama 3 Community License | https://llama.meta.com/llama3/license/ | licence text served by Ollama for the pinned tag; attribution wording 'Built with Meta Llama 3' confirmed |
| sentence-transformers/all-mpnet-base-v2 | revision `e8c3b32edf54` | Apache-2.0 | https://spdx.org/licenses/Apache-2.0.html | model card front matter at e8c3b32edf |
| roberta-large | revision `722cf37b1afa` | MIT | https://spdx.org/licenses/MIT.html | model card front matter at 722cf37b1a |
| intfloat/e5-base-v2 | revision `f52bf8ec8c71` | MIT | https://spdx.org/licenses/MIT.html | model card front matter at f52bf8ec8c |
| BAAI/bge-base-en-v1.5 | revision `a5beb1e3e68b` | MIT | https://spdx.org/licenses/MIT.html | model card front matter at a5beb1e3e6 |
| spaCy en_core_web_trf | 3.7.3 | MIT | https://spdx.org/licenses/MIT.html | installed meta.json |
| OpenAI gpt-4o-2024-08-06 (optional cloud API, not distributed) | API | OpenAI terms of use | — | service terms, not a software licence |

## Python packages (runtime and development)

| Component | Version / revision | Licence | Licence text | Verified from |
|---|---|---|---|---|
| fastapi | 0.111.1 | MIT | https://spdx.org/licenses/MIT.html | Trove classifier metadata |
| uvicorn | 0.30.6 | BSD-3-Clause | https://spdx.org/licenses/BSD-3-Clause.html | License-Expression metadata |
| pydantic | 2.13.5 | MIT | https://spdx.org/licenses/MIT.html | License-Expression metadata |
| spacy | 3.7.5 | MIT | https://spdx.org/licenses/MIT.html | Trove classifier metadata |
| spacy-transformers | 1.3.9 | MIT | https://spdx.org/licenses/MIT.html | Trove classifier metadata |
| thinc | 8.2.5 | MIT | https://spdx.org/licenses/MIT.html | Trove classifier metadata |
| sentence-transformers | 3.0.1 | Apache-2.0 | https://spdx.org/licenses/Apache-2.0.html | Trove classifier metadata |
| transformers | 4.41.2 | Apache-2.0 | https://spdx.org/licenses/Apache-2.0.html | Trove classifier metadata |
| tokenizers | 0.19.1 | Apache-2.0 | https://spdx.org/licenses/Apache-2.0.html | Trove classifier metadata |
| huggingface-hub | 0.36.2 | Apache-2.0 | https://spdx.org/licenses/Apache-2.0.html | Trove classifier metadata |
| torch | 2.3.1+cpu | BSD | BSD-style; the exact text is in the package's LICENSE file | Trove classifier metadata |
| numpy | 1.26.4 | BSD | BSD-style; the exact text is in the package's LICENSE file | Trove classifier metadata |
| scipy | 1.17.1 | BSD | BSD-style; the exact text is in the package's LICENSE file | Trove classifier metadata |
| scikit-learn | 1.9.1 | BSD-3-Clause | https://spdx.org/licenses/BSD-3-Clause.html | License-Expression metadata |
| pandas | 3.0.6 | BSD | BSD-style; the exact text is in the package's LICENSE file | Trove classifier metadata |
| statsmodels | 0.15.0 | BSD-3-Clause | https://spdx.org/licenses/BSD-3-Clause.html | License-Expression metadata |
| rank-bm25 | 0.2.2 | Apache-2.0 | https://spdx.org/licenses/Apache-2.0.html | License metadata field |
| textstat | 0.7.13 | MIT | https://spdx.org/licenses/MIT.html | License metadata field |
| matplotlib | 3.11.2 | PSF-2.0 | https://spdx.org/licenses/PSF-2.0.html | Trove classifier metadata |
| langchain | 0.2.17 | MIT | https://spdx.org/licenses/MIT.html | Trove classifier metadata |
| langchain-core | 0.2.43 | MIT | https://spdx.org/licenses/MIT.html | Trove classifier metadata |
| langchain-community | 0.2.19 | MIT | https://spdx.org/licenses/MIT.html | Trove classifier metadata |
| langchain-openai | 0.1.25 | MIT | https://spdx.org/licenses/MIT.html | Trove classifier metadata |
| openai | 1.109.1 | Apache-2.0 | https://spdx.org/licenses/Apache-2.0.html | Trove classifier metadata |
| faiss-cpu | 1.7.4 | MIT | https://spdx.org/licenses/MIT.html | Trove classifier metadata |
| pdfplumber | 0.11.10 | MIT | https://spdx.org/licenses/MIT.html | Trove classifier metadata |
| pdfminer.six | 20260107 | MIT | https://spdx.org/licenses/MIT.html | License-Expression metadata |
| python-docx | 1.2.0 | MIT | https://spdx.org/licenses/MIT.html | Trove classifier metadata |
| bert-score | 0.3.13 | MIT | https://spdx.org/licenses/MIT.html | Trove classifier metadata |
| reportlab | 4.5.1 | BSD | BSD-style; the exact text is in the package's LICENSE file | Trove classifier metadata |
| jinja2 | 3.1.6 | BSD | BSD-style; the exact text is in the package's LICENSE file | Trove classifier metadata |
| pyyaml | 6.0.3 | MIT | https://spdx.org/licenses/MIT.html | Trove classifier metadata |
| httpx | 0.27.2 | BSD-3-Clause | https://spdx.org/licenses/BSD-3-Clause.html | License-Expression metadata |
| python-multipart | 0.0.32 | Apache-2.0 | https://spdx.org/licenses/Apache-2.0.html | License-Expression metadata |
| pytest | 9.1.1 | MIT | https://spdx.org/licenses/MIT.html | License-Expression metadata |
| hypothesis | 6.168.4 | MPL-2.0 | https://spdx.org/licenses/MPL-2.0.html | License-Expression metadata |
| detect-secrets | 1.5.0 | Apache-2.0 | https://spdx.org/licenses/Apache-2.0.html | Trove classifier metadata |
| ruff | 0.16.10 | MIT | https://spdx.org/licenses/MIT.html | License-Expression metadata |

## Frontend packages

| Component | Version / revision | Licence | Licence text | Verified from |
|---|---|---|---|---|
| react | 18.3.1 | MIT | https://spdx.org/licenses/MIT.html | node_modules package.json |
| react-dom | 18.3.1 | MIT | https://spdx.org/licenses/MIT.html | node_modules package.json |
| react-router-dom | 6.30.6 | MIT | https://spdx.org/licenses/MIT.html | node_modules package.json |
| vite | 5.4.21 | MIT | https://spdx.org/licenses/MIT.html | node_modules package.json |
| @vitejs/plugin-react | 4.3.4 | MIT | https://spdx.org/licenses/MIT.html | node_modules package.json |
| typescript | 5.9.3 | Apache-2.0 | https://spdx.org/licenses/Apache-2.0.html | node_modules package.json |
| tailwindcss | 3.4.19 | MIT | https://spdx.org/licenses/MIT.html | node_modules package.json |
| postcss | 8.4.49 | MIT | https://spdx.org/licenses/MIT.html | node_modules package.json |
| autoprefixer | 10.4.20 | MIT | https://spdx.org/licenses/MIT.html | node_modules package.json |
| vitest | 2.1.9 | MIT | https://spdx.org/licenses/MIT.html | node_modules package.json |
| @testing-library/react | 16.3.3 | MIT | https://spdx.org/licenses/MIT.html | node_modules package.json |
| @testing-library/jest-dom | 6.6.3 | MIT | https://spdx.org/licenses/MIT.html | node_modules package.json |
| @testing-library/user-event | 14.6.1 | MIT | https://spdx.org/licenses/MIT.html | node_modules package.json |
| jsdom | 25.0.1 | MIT | https://spdx.org/licenses/MIT.html | node_modules package.json |

## Copyleft check

Automatic scan of **every** Python distribution on disk in the environment — direct, transitive and vendored inside
other packages (195 metadata files read from site-packages, independent of what is importable) — and every npm
package under `frontend/node_modules` (277 package.json files) for GPL/LGPL/AGPL in the licence metadata. Since
Phase P13.4 RecruitBot has no GPL dependency: the former evaluation dependencies pingouin (GPL-3.0) and krippendorff
(GPL-3.0-or-later) were replaced by `eval/reliability.py`.

- Strong copyleft (GPL/AGPL) without a permissive option: **none**
- Weak copyleft (LGPL), reported by name:
  - autocommand (vendored: setuptools/_vendor) 2.2.2: LGPLv3; a copy vendored inside setuptools (MIT; setuptools/_vendor), which spaCy, thinc and textstat require. Inside setuptools only two jaraco.text command-line helper scripts use it; RecruitBot does not import it (checked: not in sys.modules after loading the API, the eval harness, the spaCy pipeline and textstat).
- Offered under a choice that includes a permissive licence (the permissive option applies):
  - pyphen 0.18.1: LICENSE file: 'Pyphen is released under the GPL 2.0+/LGPL 2.1+/MPL 1.1 tri-license' -> used under MPL 1.1; the only dictionary RecruitBot uses (hyph_en_US.dic, via textstat) is 'BSD-style' (README_hyph_en_US.txt). Transitive dependency of textstat (ATS criterion L4).
  - text-unidecode 1.3: LICENSE.txt: 'you can redistribute it and/or modify it under the terms of either: GPL or GPLv2+, or Artistic License' -> used under the Artistic License. Needed only by python-slugify for the Kaggle CLI (development tool that downloads the Phase P14 public data); not used by RecruitBot or the evaluation code.

## To verify

Nothing — every entry above was verified from local metadata.
