"""CrackPre 啟動器 —— 從專案根目錄執行：`python main.py`。

放在根目錄，所以 `crackpre_app` 不需要動 PYTHONPATH 就 import 得到。
推論後端在 core/ 底下（crack_engine、settings、uploader…），
那些是散裝模組而不是套件，所以這裡把該目錄加進 sys.path。
"""
from __future__ import annotations

import os
import sys

_ROOT = os.path.dirname(os.path.abspath(__file__))
_BACKEND = os.path.join(_ROOT, "core")
if _BACKEND not in sys.path:
    sys.path.insert(0, _BACKEND)

# pythonw（安裝版捷徑）沒有主控台：sys.stdout / stderr 是 None，有些套件直接
# .write() 會當掉，訊息也全部消失。改寫到使用者資料夾的 log，出問題才查得到。
if sys.stdout is None or sys.stderr is None:
    _log_dir = os.path.join(os.environ.get("APPDATA") or os.path.expanduser("~"), "CrackPre")
    os.makedirs(_log_dir, exist_ok=True)
    _log = open(os.path.join(_log_dir, "crackpre.log"), "w", encoding="utf-8", buffering=1)
    sys.stdout = sys.stdout or _log
    sys.stderr = sys.stderr or _log

from crackpre_app.app import main  # noqa: E402  必須在 sys.path 設好之後

if __name__ == "__main__":
    raise SystemExit(main())
