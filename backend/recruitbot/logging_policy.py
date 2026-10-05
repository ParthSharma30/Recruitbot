"""Log hygiene (spec 14): resume, JD and answer text must never reach server logs.

Some third-party libraries log document content at DEBUG level (pdfminer logs every parsed PDF string;
httpcore/urllib3 trace HTTP traffic). Their loggers are pinned to WARNING so that even a root logger set to DEBUG
cannot emit that content. RecruitBot's own loggers only log IDs, stage names and timings.
"""

from __future__ import annotations

import logging

CONTENT_LOGGERS = ("pdfminer", "pdfplumber", "httpcore", "urllib3", "multipart", "python_multipart",
                   "docx", "faiss", "sentence_transformers", "transformers", "langchain", "langchain_core",
                   "openai", "filelock", "fsspec")


def apply_log_policy() -> None:
    for name in CONTENT_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)
