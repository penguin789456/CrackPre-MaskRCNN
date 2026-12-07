# 更新紀錄

## 3.7.1

### 新增

- **Windows 安裝檔** `CrackPre-Setup-<版本>.exe`（`installer/build_installer.py` 建置）。
  內含 python.org 的 Python 3.12 與執行期套件，不凍結、保留 pip；安裝到使用者資料夾
  （`%LOCALAPPDATA%\Programs\CrackPre`），不需要系統管理員權限。
  安裝版的 `.env` 放在 `%APPDATA%\CrackPre`，升級或解除安裝都不會刪掉。
- **CPU 與 GPU 各用自己的模型**：`model.ts`（CPU trace）與 `model_gpu.ts`（CUDA trace）。
  TorchScript 會把 trace 時的裝置寫死在圖裡，CPU 版以 `map_location="cuda"` 硬搬上
  顯卡只搬得動權重；現在 GPU 直接 `torch.jit.load(model_gpu.ts)`，不加 `map_location`。
  沒有 GPU 版模型時退回 CPU 版跑在 CPU。
- **第一次開啟時下載模型**：沒有模型就下載 `model.ts`；裝了 PyTorch CUDA 版後再詢問
  下載 `model_gpu.ts`。顯示進度、可取消，完成後以 SHA-256 驗證。
- **第一次開啟時推薦安裝 PyTorch**：依顯示卡、驅動與顯示記憶體推薦 CPU 版或
  CUDA 版，一鍵安裝並自動重開。

### 效能

- **Tello 連續辨識不再空轉**。`TelloBackend.read()` 以前直接回最新一格，不管剛才
  給過沒有；背景讀取端不停呼叫，變成霸佔 GIL 的忙迴圈（30 秒約 5,000 萬次），
  把解碼、縮放、GUI 全拖慢。改成等到有新的一格才回傳（最多等 1 秒，逾時回最後一格；
  重新連線時序號重算）：解碼 13 → 31 fps，辨識 0.5 → 6.6 fps。
- **關掉 TorchScript profiling executor**。它在第 2 次執行與每個新輸入尺寸都重新
  分析最佳化，單次 2~3.7 秒；Mask R-CNN 每張偵測數不同，最佳化幾乎無效。
  關掉後 GPU（RTX 3060）穩定每張約 120~180 ms，結果相同。

### 行為變更

- **`pip install` 不再安裝 PyTorch**（README 步驟 2），交給 App 依硬體推薦。
- 無主控台執行（`pythonw`，安裝版捷徑）時，訊息寫到 `%APPDATA%\CrackPre\crackpre.log`。
- 沒有可用推論後端時，錯誤訊息第一行直接說明缺什麼（沒裝 PyTorch／沒有模型檔）。

## 3.7.0

### 新增

- **設定可選推論裝置**（自動 / 顯卡 / 只用 CPU，`CRACK_DEVICE`）。三個後端都
  遵守；選顯卡但無法使用時退回 CPU，狀態列顯示實際裝置與是否退回。
- **設定畫面可切換推論框架**：onnxruntime 的 CPU / DirectML / CUDA 版、
  torch 的 CPU / CUDA 版。按「安裝並重新啟動」會關閉程式、另開視窗跑 pip、
  裝完自動重開（已載入的 DLL 被鎖住，無法在程式內直接換）。PyTorch CUDA 版
  依驅動支援的 CUDA 版本挑 wheel。
- `tools/convert_ts_to_onnx.py`：從 `model.ts` 直接轉 ONNX，不需要 detectron2。
  ONNX 後端已對 TorchScript 做過 84 張的跨解析度回歸，結果相符。

### 修正

- **ONNX 後端在 Anaconda 建的 venv 載不起來**（WinError 1114），`auto` 默默
  退回 torchscript。改為 import 前先載入 System32 的 VC++ 執行階段。

## 3.6.0

PySide6 桌面前端，取代原本三支各自為政的 OpenCV HighGUI / pygame 腳本。
舊腳本仍保留在 `legacy/`，可獨立執行。

### 新增

- **桌面應用** `python main.py`。啟動時選「圖片模式」或「連續模式」——
  兩者丟不丟影格的語意相反，所以做成明確選擇而不是開關。
- **預覽／辨識分離**。連續模式用下拉選行為，搭配單一「連線」鈕。
  只預覽不載模型，實測 22 fps；辨識模式跟著推論速度走（CPU 約 0.3 fps）。
- **Tello 手動飛行操控**。按鍵沿用舊 `manual-control-pygame.py`
  （↑↓←→ / W S / A D / T / L）。rc 指令頻率降到 20 Hz，符合 Tello SDK 建議。
- **拍一張（`P`）**。辨識模式立刻存已分析的畫面；預覽模式則單獨分析那一格
  再存。不看門檻也不受冷卻限制。
- **啟動即載入模型**，畫面下方顯示載入狀態與實際使用的後端。
- **設定可選推論引擎**（auto / onnx / torchscript / detectron2）。
  不可用的選項會列出並標明原因，而不是藏起來。
- 專案結構重整：`core/` `crackpre_app/` `tools/` `legacy/` `models/`
  `data/` `docs/` `requirements/` `third_party/` `bin/`。

### 修正

- **上傳 LINE 後整個程式卡住**。背景工作的回呼接的是區域 closure，PySide
  判斷不出接收端執行緒歸屬而退回 DirectConnection，導致 `QMessageBox` 在
  worker 執行緒被建立（`QObject::setParent` / `QBasicTimer::stop` 錯誤）。
  回呼改成主執行緒 QObject 的 bound method。預覽模式按 `P` 有同樣的問題，
  一併修正。
- **`T` 快速鍵會繞過起飛前置檢查**。`TelloController` 不再處理 `T`/`L`，
  改由 GUI 走與按鈕相同的路徑。
- **Tello 連線擁有權**。改由 `TelloController` 統一持有；先前 `TelloBackend`
  可能自行開一條連線，讓飛行指令靜默失效並搶占 UDP 8889。
- 修好文件裡被轉義吃掉的路徑反斜線。

### 行為變更

- **偵測過程不再自動推播 LINE**。改由使用者在命中清單手動選擇上傳。
  舊版連續模式會以每 0.2 秒一則的速度打爆 LINE 配額。
- **起飛前必須先開啟影像串流**。未開啟時顯示提示並中斷起飛，不會自動代開——
  起飛是不可逆的實體動作，不該是別的操作的副作用。
- 命中結果存到 `%APPDATA%\CrackPre\hits`，不再寫進程式目錄。

### 尚未驗證

- **飛行操控未在真機測試過**（開發環境沒有 Tello）。按鍵對應、狀態機與
  連線共用邏輯有測試涵蓋，真機的起飛／降落／rc 響應尚未實測。
- **ONNX 後端未做精度回歸**。TorchScript 已對 80 張真實影像逐位元比對通過。

---

## 3.5.3

依賴瘦身與延遲最佳化。詳見 [docs/OPTIMIZATION.md](docs/OPTIMIZATION.md)。

- 模型匯出為 TorchScript / ONNX，執行期不再需要 detectron2、pycocotools
  與 C++ Build Tools。
- RTSP 改用 OpenCV 的 FFmpeg backend，移除整串 GStreamer / PyGObject 依賴。
- 推論引擎改為 process 內單例並加上 warmup；舊版每張圖都重建 predictor 並
  重新載入 169 MB 權重。
- 連續判別改為「最新幀優先」，延遲不再累積。
- 金鑰全部移到 `.env`；Imgur API 停用，改用 ImgBB。
