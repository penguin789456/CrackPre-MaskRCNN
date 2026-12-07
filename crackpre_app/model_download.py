"""第一次開啟時下載模型。

CPU 與 GPU 各有一份 TorchScript 模型（各自在該裝置上 trace，見
crack_engine.TorchScriptBackend）。每份約 169 MB，超過 GitHub 單檔上限，放在
Google Drive。安裝檔刻意不帶模型：

- CPU 版 model.ts：沒有任何模型時下載（也是顯卡不能用時的退路）。
- GPU 版 model_gpu.ts：裝了 PyTorch CUDA 版、且推論裝置不是「只用 CPU」時才下載。

下載完用 SHA-256 驗證，避免拿到 Drive 的確認頁 HTML 或中斷的半截檔被當成模型載入。
"""
from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass

from PySide6.QtCore import QObject, QThread, Signal, Slot
from PySide6.QtWidgets import QMessageBox, QProgressDialog


@dataclass(frozen=True)
class ModelFile:
    label: str
    file_id: str
    sha256: str
    size: int

    @property
    def page(self) -> str:
        return f"https://drive.google.com/file/d/{self.file_id}/view"

    @property
    def url(self) -> str:
        # confirm=t 直接跳過大檔的「無法掃描病毒」確認頁
        return ("https://drive.usercontent.google.com/download"
                f"?id={self.file_id}&export=download&confirm=t")


CPU_MODEL = ModelFile("CPU 版模型 model.ts", "1UDN8GwKFVPjjGAHShXcWFHHe4ugDRzpe",
                      "124e8bf7eb0b74e4626d337efac3ac7a260c875a423f106b3a3ff352ca25fb8f",
                      176_534_775)
GPU_MODEL = ModelFile("GPU 版模型 model_gpu.ts", "1Rc_mWV4dZCoL5L3DB2XusO0EbYTV-sni",
                      "8ac61c16c3638a602b0b45c43f4d3aa7f31eb2822df80de3b12c95d707ce7add",
                      176_574_727)


class DownloadCancelled(Exception):
    pass


def model_missing() -> bool:
    """models/ 裡一個能用的模型檔都沒有。"""
    import crack_engine

    paths = [p for p, _ in crack_engine.BACKEND_FILES.values()] + [crack_engine.TS_GPU_PATH]
    return not any(os.path.exists(p) for p in paths)


def needed_models() -> list:
    """回傳還要下載的 [(ModelFile, 目的地路徑)]。只讀檔案與套件 metadata，不 import torch。"""
    import crack_engine

    from . import frameworks

    need = []
    if model_missing():
        need.append((CPU_MODEL, crack_engine.TS_PATH))
    torch_ver = frameworks.installed_torch() or ""
    if ("+cu" in torch_ver and crack_engine.current_device_setting() != "cpu"
            and not os.path.exists(crack_engine.TS_GPU_PATH)):
        need.append((GPU_MODEL, crack_engine.TS_GPU_PATH))
    return need


def download_model(model: ModelFile, dest: str, progress=None,
                   cancelled=lambda: False) -> None:
    """下載到 dest。progress(已下載 bytes, 總 bytes)。失敗丟例外，不留半截檔。"""
    import requests

    os.makedirs(os.path.dirname(dest), exist_ok=True)
    part = dest + ".part"
    sha = hashlib.sha256()
    done = 0
    try:
        with requests.get(model.url, stream=True, timeout=30) as resp:
            resp.raise_for_status()
            if "text/html" in resp.headers.get("Content-Type", ""):
                raise RuntimeError(
                    "Google Drive 回傳的是網頁不是檔案（可能是下載次數超過上限），"
                    "請稍後再試，或用瀏覽器手動下載。")
            total = int(resp.headers.get("Content-Length") or model.size)
            with open(part, "wb") as f:
                for chunk in resp.iter_content(chunk_size=1 << 20):
                    if cancelled():
                        raise DownloadCancelled()
                    f.write(chunk)
                    sha.update(chunk)
                    done += len(chunk)
                    if progress:
                        progress(done, total)
        if sha.hexdigest() != model.sha256:
            raise RuntimeError(
                f"{model.label} 驗證失敗（{done:,} bytes，SHA-256 不符），請重新下載。")
        os.replace(part, dest)
    finally:
        if os.path.exists(part):
            try:
                os.remove(part)
            except OSError:
                pass


class _Worker(QObject):
    progress = Signal(str, int, int)    # 標籤、已下載、總數
    finished = Signal(str)              # 空字串 = 全部成功，否則是錯誤訊息

    def __init__(self, jobs) -> None:
        super().__init__()
        self.jobs = jobs
        self.cancel = False

    @Slot()
    def run(self) -> None:
        try:
            for model, dest in self.jobs:
                download_model(model, dest,
                               lambda d, t, m=model: self.progress.emit(m.label, d, t),
                               lambda: self.cancel)
            self.finished.emit("")
        except DownloadCancelled:
            self.finished.emit("已取消下載。")
        except Exception as exc:  # noqa: BLE001 - 顯示給使用者
            self.finished.emit(f"{type(exc).__name__}: {exc}")


def offer_model_download(parent) -> bool:
    """有缺的模型就詢問並下載。回傳 True 表示沒有缺的了。"""
    jobs = needed_models()
    if not jobs:
        return True
    names = "\n".join(f"• {m.label}（{m.size / 1024 ** 2:.0f} MB）" for m, _ in jobs)
    why = ("已安裝 PyTorch CUDA 版，用顯卡推論需要 GPU 版模型。"
           if all(m is GPU_MODEL for m, _ in jobs)
           else "還沒有裂縫辨識模型。")
    answer = QMessageBox.question(
        parent, "下載模型",
        f"{why}要現在從 Google Drive 下載嗎？\n\n{names}\n\n"
        "不下載也能開啟；下次開啟會再詢問。")
    if answer != QMessageBox.Yes:
        return False

    dlg = QProgressDialog("正在下載模型…", "取消", 0, 1000, parent)
    dlg.setWindowTitle("下載模型")
    dlg.setMinimumDuration(0)
    dlg.setAutoClose(False)
    dlg.setAutoReset(False)

    thread = QThread(parent)
    worker = _Worker(jobs)
    worker.moveToThread(thread)
    result = {}

    def on_progress(label, done, total):
        dlg.setValue(int(done * 1000 / max(total, 1)))
        dlg.setLabelText(f"正在下載 {label}… {done / 1024 ** 2:.0f} / {total / 1024 ** 2:.0f} MB")

    def on_finished(msg):
        result["msg"] = msg
        thread.quit()
        dlg.done(0)                  # autoClose 關掉了，reset() 不會關閉對話框

    worker.progress.connect(on_progress)
    worker.finished.connect(on_finished)
    dlg.canceled.connect(lambda: setattr(worker, "cancel", True))
    thread.started.connect(worker.run)
    thread.start()
    dlg.exec()
    if "msg" not in result:          # 對話框被關掉但下載還在跑：要求停止並等它收尾
        worker.cancel = True
    thread.quit()
    thread.wait()

    msg = result.get("msg", "已取消下載。")
    if msg:
        manual = "\n".join(f"{m.label}：{m.page}\n  放到 {dest}" for m, dest in jobs)
        QMessageBox.warning(parent, "模型下載失敗",
                            f"{msg}\n\n也可以手動下載：\n{manual}")
        return False
    return True
