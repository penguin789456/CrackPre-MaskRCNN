"""推論框架（onnxruntime / torch 的 CPU 或 GPU 版）的偵測與切換安裝。

為什麼不在程式裡直接 pip install：onnxruntime 與 torch 的 DLL 一旦被這個
process 載入，Windows 就鎖住那些檔案，pip 解除安裝會 "Access is denied"。
所以設定畫面只負責「排程」：開一個獨立的主控台視窗跑本模組，等主程式結束、
DLL 釋放之後再跑 pip，裝完自動重新開啟 CrackPre。

    python -m crackpre_app.frameworks --plan ort-directml --wait-pid 1234 --relaunch main.py

本模組刻意不 import core/ 或 PySide6，安裝器那個 process 才不會又鎖到 DLL。
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from importlib import metadata

# 與 requirements/ 裡的版本一致；換版本要連同模型匯出一起驗證過
ORT_VERSION = "1.22.0"
TORCH_VERSION = "2.7.0"
TORCHVISION_VERSION = "0.22.0"

#: onnxruntime 的三種發行版共用同一個 import 名稱，同時裝兩個會互相覆蓋檔案，
#: 所以切換前一律全部移除。
ORT_DISTS = ("onnxruntime", "onnxruntime-gpu", "onnxruntime-directml")

_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_NEW_CONSOLE = getattr(subprocess, "CREATE_NEW_CONSOLE", 0)


# --------------------------------------------------------------------------
# 偵測
# --------------------------------------------------------------------------


def _dist_version(name: str):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def installed_onnxruntime():
    """回傳 (發行版名稱, 版本)；沒裝回 (None, None)。只讀 metadata，不 import。"""
    for name in ORT_DISTS:
        ver = _dist_version(name)
        if ver:
            return name, ver
    return None, None


def installed_torch():
    """回傳 torch 版本字串（例如 2.7.0+cpu）；沒裝回 None。"""
    return _dist_version("torch")


def nvidia_gpu():
    """回傳 (顯卡名稱, 驅動支援的 CUDA 版本 float)；沒有 NVIDIA 顯卡回 None。"""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        out = subprocess.run([exe], capture_output=True, text=True, timeout=10,
                             creationflags=_NO_WINDOW).stdout
        name = subprocess.run(
            [exe, "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10,
            creationflags=_NO_WINDOW).stdout.strip().splitlines()
    except (OSError, subprocess.SubprocessError):
        return None
    m = re.search(r"CUDA Version:\s*([\d.]+)", out)
    if not name or not m:
        return None
    return name[0].strip(), float(m.group(1))


def nvidia_vram_mb():
    """第一張 NVIDIA 顯卡的顯示記憶體（MB）；查不到回 None。"""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        out = subprocess.run(
            [exe, "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
            creationflags=_NO_WINDOW).stdout.strip().splitlines()
        return int(out[0]) if out else None
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


#: 實測 model_gpu.ts 在 1333×750 輸入的顯示記憶體峰值約 410 MB（MX330 2 GB 可跑，
#: 比 CPU 快約 2.9 倍）。留給桌面與 CUDA context 的餘裕後取 1.5 GB。
MIN_VRAM_MB_FOR_CUDA = 1536


def recommend_torch(plans=None):
    """依這台電腦的硬體推薦 PyTorch 方案，回傳 (plan key, 理由)。"""
    plans = {p.key: p for p in (plans or build_plans())}
    cuda = plans.get("torch-cuda")
    gpu = nvidia_gpu()
    if gpu is None:
        return "torch-cpu", "沒有偵測到 NVIDIA 顯示卡，用 CPU 版即可。"
    if cuda is None or not cuda.ok:
        return "torch-cpu", f"{gpu[0]}：{cuda.reason if cuda else '無法使用 CUDA'}。"
    vram = nvidia_vram_mb()
    if vram is not None and vram < MIN_VRAM_MB_FOR_CUDA:
        return "torch-cpu", (
            f"{gpu[0]} 只有 {vram / 1024:.1f} GB 顯示記憶體，跑這個模型很可能不夠，"
            "CUDA 版下載約 3 GB 卻可能用不上，建議先用 CPU 版。")
    return "torch-cuda", f"偵測到 {gpu[0]}，CUDA 版推論會快很多。"


def torch_cuda_tag(driver_cuda: float):
    """依驅動能跑的 CUDA 版本挑 PyTorch wheel；驅動太舊回 None。

    wheel 的 CUDA 版本不能高於驅動支援的版本，否則 torch.cuda.is_available()
    會是 False（例如 560 版驅動只到 12.6，裝 cu128 就用不了顯卡）。
    """
    for tag, need in (("cu128", 12.8), ("cu126", 12.6), ("cu118", 11.8)):
        if driver_cuda >= need:
            return tag
    return None


def has_gpu_framework() -> bool:
    """目前裝的框架裡，至少有一個能用顯卡。"""
    dist, _ = installed_onnxruntime()
    torch_ver = installed_torch() or ""
    return dist in ("onnxruntime-gpu", "onnxruntime-directml") or "+cu" in torch_ver


# --------------------------------------------------------------------------
# 安裝方案
# --------------------------------------------------------------------------


@dataclass
class Plan:
    key: str
    label: str
    steps: list = field(default_factory=list)   # 每一步是一串 pip 參數
    ok: bool = True
    reason: str = ""
    current: bool = False


def build_plans() -> list:
    gpu = nvidia_gpu()
    ort_dist, _ = installed_onnxruntime()
    torch_ver = installed_torch() or ""
    remove_ort = ["uninstall", "-y", *ORT_DISTS]

    plans = [
        Plan("ort-cpu", "ONNX Runtime — CPU",
             [remove_ort, ["install", f"onnxruntime=={ORT_VERSION}"]],
             current=ort_dist == "onnxruntime"),
        Plan("ort-directml", "ONNX Runtime — DirectML（任何品牌顯卡，不必裝 CUDA）",
             [remove_ort, ["install", f"onnxruntime-directml=={ORT_VERSION}"]],
             ok=sys.platform == "win32", reason="" if sys.platform == "win32" else "限 Windows",
             current=ort_dist == "onnxruntime-directml"),
        # [cuda,cudnn] 讓 pip 一起帶 CUDA / cuDNN 執行階段，不必另外裝 Toolkit
        Plan("ort-cuda", "ONNX Runtime — CUDA（NVIDIA，約 1 GB）",
             [remove_ort, ["install", f"onnxruntime-gpu[cuda,cudnn]=={ORT_VERSION}"]],
             ok=gpu is not None, reason="" if gpu else "沒偵測到 NVIDIA 顯卡",
             current=ort_dist == "onnxruntime-gpu"),
    ]

    def torch_step(tag):
        return [["install",
                 f"torch=={TORCH_VERSION}+{tag}",
                 f"torchvision=={TORCHVISION_VERSION}+{tag}",
                 "--extra-index-url", f"https://download.pytorch.org/whl/{tag}"]]

    # PyPI 上的 Windows torch 就是 CPU 版，metadata 版本沒有 +cpu 後綴
    plans.append(Plan("torch-cpu", "PyTorch — CPU（約 300 MB）", torch_step("cpu"),
                      current=bool(torch_ver) and "+cu" not in torch_ver))
    tag = torch_cuda_tag(gpu[1]) if gpu else None
    if gpu is None:
        why = "沒偵測到 NVIDIA 顯卡"
    elif tag is None:
        why = f"顯卡驅動太舊（只支援 CUDA {gpu[1]}），請先更新驅動"
    else:
        why = ""
    plans.append(Plan("torch-cuda",
                      f"PyTorch — CUDA {tag or ''}（NVIDIA，約 3 GB）",
                      torch_step(tag) if tag else [],
                      ok=tag is not None, reason=why,
                      current=bool(tag) and torch_ver.endswith(f"+{tag}")))
    return plans


def can_install():
    """回傳 (能否安裝, 原因)。打包後的執行檔沒有 pip 可用。"""
    if getattr(sys, "frozen", False):
        return False, "打包版無法切換框架，請改用原始碼版執行"
    return True, ""


def _console_python() -> str:
    """pythonw.exe 沒有主控台，安裝過程要看得到，改用同目錄的 python.exe。"""
    exe = sys.executable
    if os.path.basename(exe).lower() == "pythonw.exe":
        alt = os.path.join(os.path.dirname(exe), "python.exe")
        if os.path.exists(alt):
            return alt
    return exe


def launch(plan_key: str, relaunch_script: str) -> None:
    """開新主控台跑安裝器。呼叫端之後要自己結束主程式，安裝器才會開始。"""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cmd = [_console_python(), "-m", "crackpre_app.frameworks",
           "--plan", plan_key, "--wait-pid", str(os.getpid()),
           "--relaunch", relaunch_script]
    if os.path.basename(sys.executable).lower() == "pythonw.exe":
        cmd.append("--gui")              # 目前是無主控台執行，重開也一樣
    subprocess.Popen(cmd, cwd=root, creationflags=_NEW_CONSOLE, close_fds=True)


# --------------------------------------------------------------------------
# 安裝器（獨立 process）
# --------------------------------------------------------------------------


def _wait_for_exit(pid: int, timeout_s: int = 120) -> bool:
    if sys.platform != "win32":
        return True
    import ctypes

    synchronize = 0x00100000
    k32 = ctypes.windll.kernel32
    handle = k32.OpenProcess(synchronize, False, pid)
    if not handle:
        return True                      # 已經結束了
    try:
        return k32.WaitForSingleObject(handle, timeout_s * 1000) == 0
    finally:
        k32.CloseHandle(handle)


def _run_installer(args) -> int:
    plans = {p.key: p for p in build_plans()}
    plan = plans.get(args.plan)
    if plan is None or not plan.steps:
        print(f"未知或無法使用的方案：{args.plan}")
        return 2

    print(f"== CrackPre 推論框架安裝：{plan.label} ==\n")
    if args.wait_pid:
        print("等待 CrackPre 關閉…")
        if not _wait_for_exit(args.wait_pid):
            print("CrackPre 兩分鐘內沒有關閉，取消安裝（檔案可能還被鎖住）。")
            return 3

    for step in plan.steps:
        cmd = [sys.executable, "-m", "pip", *step]
        if step[0] == "install":
            cmd.append("--no-warn-script-location")   # 內嵌 Python 的 Scripts 不在 PATH，正常
        print("\n> " + " ".join(cmd[1:]), flush=True)
        if subprocess.call(cmd) != 0:
            print("\n安裝失敗，請看上方 pip 訊息。")
            return 1

    print("\n安裝完成。")
    if args.relaunch:
        print("重新開啟 CrackPre…")
        # 安裝版的捷徑是用 pythonw 開（沒有主控台），重開也照辦；原始碼版沒有
        # pythonw 時退回 python 並給它自己的主控台。
        gui_py = os.path.join(os.path.dirname(sys.executable), "pythonw.exe")
        if os.path.exists(gui_py) and args.gui:
            cmd, flags = [gui_py, args.relaunch], 0
        else:
            cmd, flags = [sys.executable, args.relaunch], _NEW_CONSOLE
        subprocess.Popen(cmd, cwd=os.path.dirname(os.path.abspath(args.relaunch)),
                         creationflags=flags, close_fds=True)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--plan", help="要安裝的方案 key")
    ap.add_argument("--wait-pid", type=int, default=0)
    ap.add_argument("--relaunch", default="")
    ap.add_argument("--gui", action="store_true", help="用 pythonw 重開（不開主控台）")
    ap.add_argument("--list", action="store_true", help="列出方案與目前安裝狀態")
    args = ap.parse_args(argv)

    if args.list or not args.plan:
        print(f"onnxruntime: {installed_onnxruntime()}  torch: {installed_torch()}")
        print(f"NVIDIA: {nvidia_gpu()}")
        for p in build_plans():
            flag = "*" if p.current else " "
            state = "" if p.ok else f"  （不可用：{p.reason}）"
            print(f" {flag} {p.key:13s} {p.label}{state}")
        return 0

    rc = _run_installer(args)
    if rc != 0:
        try:
            input("\n按 Enter 關閉視窗…")
        except EOFError:
            pass
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
