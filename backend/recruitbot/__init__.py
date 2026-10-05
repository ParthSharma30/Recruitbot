"""RecruitBot backend.

Local/offline by default (spec 1.9, 14): unless the environment says otherwise, Hugging Face libraries are put in
offline mode so cached models are used and nothing is fetched from the network at runtime. `make models`
downloads the models beforehand. Set HF_HUB_OFFLINE=0 explicitly to allow downloads.
"""

import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
