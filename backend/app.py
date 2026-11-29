"""TeluguSpeech-AI web application.

Thin shim over ``teluguspeech.web``. The implementation lives in the package
so it can be tested in-process; this module exists only to keep the documented
startup command (``uvicorn app:app``) working.
"""

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(_ROOT / "src"))

from teluguspeech.web import create_app  # noqa: E402

app = create_app()
