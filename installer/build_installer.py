"""建置 Windows 安裝檔：dist\\CrackPre-Setup-<版本>.exe

做法是「附一份 Python，不凍結」：安裝檔裡放 python.org 的 embeddable Python
與已裝好的 requirements-runtime.txt，加上 CrackPre 原始碼。不含模型與 PyTorch——
模型在第一次開啟時下載，PyTorch 由 App 依硬體推薦安裝（所以 Python 必須帶 pip）。

    python installer\\build_installer.py            # 完整建置
    python installer\\build_installer.py --no-iscc  # 只組 build\\stage，不產生 exe

需要 Inno Setup 6（ISCC.exe）。下載的 Python 與 get-pip 會快取在 build\\cache。
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / "build"
CACHE = BUILD / "cache"
STAGE = BUILD / "stage"
DIST = ROOT / "dist"

PY_VERSION = "3.12.10"          # 3.12 最後一個有官方 Windows 二進位檔的版本
PY_TAG = "312"
PY_URL = f"https://www.python.org/ftp/python/{PY_VERSION}/python-{PY_VERSION}-embed-amd64.zip"
GET_PIP_URL = "https://bootstrap.pypa.io/get-pip.py"

#: 要放進安裝檔的原始碼（只取 git 追蹤的檔案，不會把 .env 或模型帶進去）
APP_PATHS = ["main.py", "crackpre_app", "core", "models/model_manifest.json",
             "requirements/requirements-runtime.txt", "README.md", "CHANGELOG.md",
             ".env.example"]


def version() -> str:
    text = (ROOT / "crackpre_app" / "__init__.py").read_text(encoding="utf-8")
    return re.search(r'__version__\s*=\s*"([^"]+)"', text).group(1)


def fetch(url: str, dest: Path) -> Path:
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"下載 {url}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(dest)
    return dest


def run(cmd, **kw):
    print("> " + " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], check=True, **kw)


def build_python(pydir: Path) -> Path:
    with zipfile.ZipFile(fetch(PY_URL, CACHE / Path(PY_URL).name)) as z:
        z.extractall(pydir)

    # embeddable Python 只看 ._pth 決定 sys.path，而且預設不跑 site（裝不了套件、
    # 也不會加入 script 所在資料夾）。改成：標準庫 + 程式碼資料夾 + site-packages。
    (pydir / f"python{PY_TAG}._pth").write_text(
        f"python{PY_TAG}.zip\n.\n..\\app\nLib\\site-packages\nimport site\n",
        encoding="utf-8")

    python = pydir / "python.exe"
    run([python, fetch(GET_PIP_URL, CACHE / "get-pip.py"), "--no-warn-script-location"])
    run([python, "-m", "pip", "install", "--no-warn-script-location",
         "-r", ROOT / "requirements" / "requirements-runtime.txt"])
    return python


def copy_app(appdir: Path) -> None:
    # --others --exclude-standard：還沒 commit 的新檔也要帶，但 .gitignore 擋掉的不帶
    tracked = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard",
                              "--deduplicate", *APP_PATHS], cwd=ROOT, check=True,
                             capture_output=True, text=True).stdout.splitlines()
    if not tracked:
        raise SystemExit("git ls-files 沒有列出任何檔案，請在 repo 裡執行")
    for rel in tracked:
        dst = appdir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / rel, dst)
    # 標記為安裝版：.env 改放 %APPDATA%\CrackPre（見 core/settings.py）
    (appdir / ".installed").write_text("installed by CrackPre-Setup\n", encoding="utf-8")
    print(f"複製程式碼 {len(tracked)} 個檔案")


def smoke_test(python: Path) -> None:
    """在組好的環境裡 import 一遍。不載模型（安裝檔本來就不含模型與 torch）。"""
    code = ("import sys; sys.path.insert(0, r'%s');"
            "import PySide6.QtWidgets, cv2, numpy, PIL, onnxruntime, requests;"
            "import crack_engine, settings;"
            "import crackpre_app.gui, crackpre_app.frameworks, crackpre_app.model_download;"
            "assert settings.INSTALLED, '.installed 標記沒生效';"
            "print('smoke test OK', sys.version.split()[0])") % (STAGE / "app" / "core")
    run([python, "-I", "-c", code], cwd=STAGE / "app",
        env={**os.environ, "QT_QPA_PLATFORM": "offscreen"})


def find_iscc():
    candidates = [shutil.which("ISCC.exe"), shutil.which("iscc")]
    for base in (os.environ.get("ProgramFiles(x86)"), os.environ.get("ProgramFiles"),
                 os.path.join(os.environ.get("LOCALAPPDATA", ""), "Programs")):
        if base:
            candidates.append(os.path.join(base, "Inno Setup 6", "ISCC.exe"))
    return next((c for c in candidates if c and os.path.exists(c)), None)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--no-iscc", action="store_true", help="只組 stage，不產生安裝檔")
    args = ap.parse_args()

    ver = version()
    print(f"CrackPre {ver}，Python {PY_VERSION}")
    if STAGE.exists():
        shutil.rmtree(STAGE)
    python = build_python(STAGE / "python")
    copy_app(STAGE / "app")
    smoke_test(python)

    if args.no_iscc:
        print(f"stage 完成：{STAGE}")
        return 0
    iscc = find_iscc()
    if not iscc:
        raise SystemExit("找不到 Inno Setup 6 的 ISCC.exe：winget install JRSoftware.InnoSetup")
    DIST.mkdir(exist_ok=True)
    run([iscc, f"/DAppVersion={ver}", f"/DStageDir={STAGE}", f"/DOutputDir={DIST}",
         ROOT / "installer" / "CrackPre.iss"])
    print(f"完成：{DIST / f'CrackPre-Setup-{ver}.exe'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
