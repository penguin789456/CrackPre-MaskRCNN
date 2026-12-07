"""影像來源後端。

一個小介面，讓偵測引擎與來源解耦。實作：
    FakeBackend    測試用，餵一疊固定影格
    ImageBackend   圖片模式：一批檔案跑完就結束
    VideoBackend   本機影片檔，可循環（沒有無人機時測連續模式用）
    TelloBackend   Tello EDU
    RtspBackend    RTSP 串流（OpenCV/FFmpeg；有 GStreamer 就優先用）
"""
from __future__ import annotations

import os
import threading
import time
from abc import ABC, abstractmethod
from typing import Optional

import numpy as np


class CaptureBackend(ABC):
    """產生 BGR 影格。生命週期：start() -> read()* -> stop()/release()。"""

    name: str = "base"
    #: 連續來源會一直吐影格；有限來源（圖片、非循環影片）跑完就回 None
    is_live: bool = True

    @classmethod
    def is_available(cls) -> bool:
        return True

    @abstractmethod
    def start(self) -> None:
        """開啟來源，失敗要丟例外。"""

    @abstractmethod
    def read(self) -> Optional[np.ndarray]:
        """回傳下一格 BGR 影像；來源結束回 None。"""

    def label(self, index: int) -> str:
        """給這一格的顯示名稱，存檔時當檔名用。"""
        return f"frame_{index:06d}"

    def stop(self) -> None:
        """停止產生影格（可重複呼叫）。"""

    def release(self) -> None:
        self.stop()


class FakeBackend(CaptureBackend):
    """餵一疊預先準備好的影格。測試與 --selftest 用。"""

    name = "fake"

    def __init__(self, frames, loop: bool = False) -> None:
        self._frames = list(frames)
        self._loop = loop
        self._i = 0
        self._started = False
        self.is_live = loop

    def start(self) -> None:
        self._started = True
        self._i = 0

    def read(self) -> Optional[np.ndarray]:
        if not self._started:
            raise RuntimeError("backend not started")
        if self._i >= len(self._frames):
            if not self._loop or not self._frames:
                return None
            self._i = 0
        frame = self._frames[self._i]
        self._i += 1
        return frame

    def stop(self) -> None:
        self._started = False


class ImageBackend(CaptureBackend):
    """圖片模式：依序讀一批圖片檔，讀完就結束。"""

    name = "image"
    is_live = False

    def __init__(self, paths) -> None:
        self.paths = list(paths)
        self._i = 0

    def start(self) -> None:
        self._i = 0
        if not self.paths:
            raise RuntimeError("沒有選擇任何圖片")

    def read(self) -> Optional[np.ndarray]:
        import cv2

        # 跳過讀不進來的檔案，不要因為一張壞圖就中斷整批
        while self._i < len(self.paths):
            path = self.paths[self._i]
            self._i += 1
            img = cv2.imread(path)
            if img is not None:
                self._last = path
                return img
            print(f"[sources] 略過無法讀取的檔案: {path}")
        return None

    def label(self, index: int) -> str:
        path = getattr(self, "_last", None)
        if path:
            return os.path.splitext(os.path.basename(path))[0]
        return super().label(index)

    @property
    def total(self) -> int:
        return len(self.paths)


class VideoBackend(CaptureBackend):
    """本機影片檔。預設循環播放，方便長時間測試連續模式。"""

    name = "video"

    def __init__(self, path: str, loop: bool = True) -> None:
        self.path = path
        self.loop = loop
        self.is_live = loop
        self._cap = None

    def start(self) -> None:
        import cv2

        if not os.path.exists(self.path):
            raise RuntimeError(f"找不到影片檔: {self.path}")
        cap = cv2.VideoCapture(self.path)
        if not cap.isOpened():
            raise RuntimeError(f"無法開啟影片檔: {self.path}")
        self._cap = cap

    def read(self) -> Optional[np.ndarray]:
        import cv2

        if self._cap is None:
            raise RuntimeError("backend not started")
        ok, frame = self._cap.read()
        if not ok:
            if not self.loop:
                return None
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self._cap.read()
            if not ok:
                return None
        return frame

    def stop(self) -> None:
        if self._cap is not None:
            self._cap.release()

    def release(self) -> None:
        self.stop()
        self._cap = None


class TelloBackend(CaptureBackend):
    """Tello EDU 影像串流（djitellopy）。

    可以傳入一個**已經連線**的 Tello 實例——手動飛行操控時 TelloController
    會持有連線，這裡就只負責讀影格。兩邊各自 Tello() 會搶同一個 UDP 埠
    （8889），第二個必定失敗。

    自己建立連線時（tello=None）才會在 release() 關閉它；外部傳進來的連線
    生命週期歸呼叫端管，這裡不會擅自關掉別人的飛機。
    """

    name = "tello"

    @classmethod
    def is_available(cls) -> bool:
        try:
            import djitellopy  # noqa: F401

            return True
        except Exception:
            return False

    def __init__(self, tello=None) -> None:
        self._tello = tello
        self._owns = tello is None
        self._reader = None      # read() 上次用的 TelloFrameReader
        self._last_seq = 0       # read() 上次回傳那一格的序號

    def start(self) -> None:
        if self._tello is None:
            from djitellopy import Tello

            self._tello = Tello()
            self._tello.connect()
        # 借來的連線也可能串流已關（上一次「停止」關的），要開回來
        if not self._tello.stream_on:
            self._tello.streamon()
        ensure_frame_reader(self._tello)

    #: 第一格畫面最多等這麼久；Tello 正常 streamon 後 2–3 秒就有畫面
    FIRST_FRAME_TIMEOUT_S = 10.0
    #: 等下一格新畫面最多這麼久；超過（串流暫停／重連中）就先回最後一格
    NEW_FRAME_TIMEOUT_S = 1.0

    def read(self) -> Optional[np.ndarray]:
        """回傳**新的**一格；沒有新畫面時會等（最多 NEW_FRAME_TIMEOUT_S）。

        以前直接回 reader.frame，不管是不是剛才給過的同一格。連續辨識的
        _LatestFrameReader 會在背景不停呼叫 read()，於是變成忙迴圈：實測 30 秒
        空轉約 5,000 萬次、霸佔 GIL，把解碼（13 fps）、縮放、貼 mask、GUI
        全部拖慢，辨識只剩 0.5 fps。改成等新畫面之後：解碼 31 fps、辨識 6.6 fps。
        """
        if self._tello is None:
            raise RuntimeError("backend not started")
        reader = ensure_frame_reader(self._tello)
        if reader is not self._reader:       # 重新連線會換新的讀取器，序號重算
            self._reader, self._last_seq = reader, 0
        if reader.frame is None:
            if not reader.wait_frame(self.FIRST_FRAME_TIMEOUT_S):
                raise RuntimeError(
                    f"Tello 影像串流 {self.FIRST_FRAME_TIMEOUT_S:.0f} 秒內沒有畫面，"
                    "請再按一次「連線」")
        frame, self._last_seq = reader.wait_newer(
            self._last_seq, self.NEW_FRAME_TIMEOUT_S)
        return frame

    def stop(self) -> None:
        """停止影像：收掉讀取執行緒並 streamoff。

        借來的連線也一樣做。串流不關的話飛機會一直往 UDP 11111 推封包，
        下次連線時解碼器接在一段殘缺的 H.264 中間，畫面容易卡住不動；
        關掉、下次 start() 再 streamon，從乾淨的關鍵幀開始。
        """
        if self._tello is None:
            return
        stop_frame_reader(self._tello)
        streamoff_once(self._tello)

    def release(self) -> None:
        self.stop()
        if not self._owns:
            return                      # 連線是別人的，只關影像不斷線
        if self._tello is not None:
            # 不讓 end() 依它自己記的 is_flying 偷偷送 land；串流也已經關了
            self._tello.is_flying = False
            self._tello.stream_on = False
            try:
                self._tello.end()
            except Exception:
                pass
            self._tello = None


class TelloFrameReader:
    """Tello 影像讀取執行緒，取代 djitellopy 的 ``BackgroundFrameRead``。

    原版把 container 開成讀取永不逾時（``timeout=(5, None)``），串流一停
    ——降落、緊急停止、Wi-Fi 掉——執行緒就永遠卡在 ``av_read_frame``，
    ``stop()`` 設的旗標沒人看，container 關不掉、UDP 11111 一直被占，下一次
    streamon 之後 ``av.open`` 只會 ``bind failed (10048)``。實測過的 log 裡
    每次重連失敗都是這條路。

    這裡讀取有 1 秒逾時。PyAV 的逾時一觸發 container 就報廢（實測：之後每次
    decode 都立刻 ExitError，就算封包回來了也一樣），所以做法是關掉重開，
    直到 ``stop()`` 或畫面回來。stop() 之後最多 ``OPEN_TIMEOUT_S`` 秒執行緒
    一定結束、port 一定釋放。

    ``frame`` 直接給 BGR（全專案統一），省掉一次色彩轉換。
    """

    OPEN_TIMEOUT_S = 3.0
    READ_TIMEOUT_S = 1.0
    #: av.open 立刻失敗（例如 port 還被舊的讀取器占著）時，隔多久再試
    RETRY_DELAY_S = 0.5

    def __init__(self, address: str) -> None:
        self.address = address
        self.stopped = False
        self._frame: Optional[np.ndarray] = None
        #: 每解出一格就 +1，讓讀取端分辨「新的一格」還是「同一格又拿一次」
        self._seq = 0
        self._lock = threading.Lock()
        self._new_frame = threading.Condition(self._lock)
        self._got_first = threading.Event()
        self.worker = threading.Thread(
            target=self._run, name="tello-video", daemon=True)
        self.worker.start()

    @property
    def frame(self) -> Optional[np.ndarray]:
        with self._lock:
            return self._frame

    def wait_frame(self, timeout: float) -> bool:
        return self._got_first.wait(timeout)

    def wait_newer(self, after_seq: int, timeout: float):
        """等到出現比 ``after_seq`` 更新的一格，回傳 ``(frame, seq)``。

        逾時（串流暫停、重連中）就回傳目前最後一格，seq 不變——呼叫端照舊拿得到
        畫面，不會整個卡住；串流回來之後自然又拿到新的。
        """
        with self._new_frame:
            self._new_frame.wait_for(
                lambda: self._seq > after_seq or self.stopped, timeout)
            return self._frame, self._seq

    def stop(self) -> None:
        self.stopped = True
        with self._new_frame:
            self._new_frame.notify_all()   # 叫醒卡在 wait_newer 的讀取端

    def _run(self) -> None:
        import av

        while not self.stopped:
            started = time.monotonic()
            try:
                container = av.open(
                    self.address,
                    timeout=(self.OPEN_TIMEOUT_S, self.READ_TIMEOUT_S))
            except Exception:
                # 逾時（沒封包）就直接再試；其他錯誤（port 被占等）稍等一下
                if time.monotonic() - started < self.RETRY_DELAY_S:
                    time.sleep(self.RETRY_DELAY_S)
                continue
            try:
                for frame in container.decode(video=0):
                    if self.stopped:
                        break
                    arr = frame.to_ndarray(format="bgr24")
                    with self._new_frame:
                        self._frame = arr
                        self._seq += 1
                        self._new_frame.notify_all()
                    self._got_first.set()
            except Exception:
                pass                    # 讀取逾時或解碼錯誤：重開
            finally:
                container.close()


def ensure_frame_reader(tello) -> TelloFrameReader:
    """拿到這條 Tello 連線的影像讀取器，沒有就建一個。

    掛在 ``tello.background_frame_read`` 上，讓 djitellopy 自己的 ``streamoff()``
    / ``end()`` 也會呼叫到它的 ``stop()``。
    """
    reader = getattr(tello, "background_frame_read", None)
    if not isinstance(reader, TelloFrameReader):
        if reader is not None:
            stop_frame_reader(tello)    # 別人建的 djitellopy 原版，先收掉
        reader = TelloFrameReader(tello.get_udp_video_address())
        tello.background_frame_read = reader
    return reader


def flush_responses(tello) -> None:
    """丟掉 djitellopy 回應佇列裡的舊資料。

    那個佇列是永不清空的 FIFO：某個指令逾時後才到的回覆，會被下一個指令當成
    自己的結果（實測 land 逾時後，接著的 takeoff 就把那個 'error' 吃掉了，
    之後每個回應都錯一格）。送重要指令前先清。
    """
    try:
        tello.get_own_udp_object()["responses"].clear()
    except Exception:
        pass


#: 收尾用的 streamoff 只送一次、等這麼久。djitellopy 預設 3 次 × 7 秒，
#: 飛機不回應時會凍 21 秒。
STREAMOFF_TIMEOUT_S = 3.0


def streamoff_once(tello, timeout: float = STREAMOFF_TIMEOUT_S) -> None:
    """送一次 streamoff、最多等 timeout 秒，結果不重要。"""
    flush_responses(tello)
    try:
        tello.send_command_with_return("streamoff", timeout=timeout)
    except Exception:
        pass
    tello.stream_on = False


def stop_frame_reader(tello, timeout: float = 4.5) -> None:
    """把影像讀取執行緒收掉，釋放 UDP 11111。

    我們自己的 TelloFrameReader 讀取有逾時，最慢 OPEN_TIMEOUT_S 秒內一定結束並
    自己關 container。若掛著的是 djitellopy 原版（stop() 只設旗標、要等下一格
    才關），就等它一下；還活著的話也不能從這邊關 container——PyAV 不是執行緒
    安全的——只能放著。
    """
    reader = getattr(tello, "background_frame_read", None)
    if reader is None:
        return
    reader.stop()
    worker = getattr(reader, "worker", None)
    if worker is not None and worker.is_alive():
        worker.join(timeout)
    if isinstance(reader, TelloFrameReader):
        if worker.is_alive():
            print("[tello] 影像讀取執行緒未在時限內結束（不應發生）")
    elif worker is None or not worker.is_alive():
        try:
            reader.container.close()    # 執行緒先前因例外死掉時補關
        except Exception:
            pass
    else:
        print("[tello] djitellopy 影像讀取執行緒未結束，UDP 11111 可能仍被占用")
    tello.background_frame_read = None


class RtspBackend(CaptureBackend):
    """RTSP 串流。

    有 GStreamer 就優先用，否則退回 OpenCV 內建的 FFmpeg。opencv-python 的
    wheel 已經帶 H.265 解碼，所以沒裝 GStreamer 也能運作。

    擷取一律在自己的執行緒全速讀，read() 只拿最新一格。呼叫端讀得比相機慢
    （預覽節流、推論）時，FFmpeg 的接收 buffer 會滿、封包被丟，H.265 就找不到
    參考幀（log 洗出 "Could not find ref with POC"），畫面變成灰底加方塊。
    實測 30 fps 的相機，每格多等 40 ms 就從 1 次錯誤變 17 次。
    """

    name = "rtsp"

    DEFAULT_URL = "rtsp://192.168.144.25:8554/main.264"

    #: 這麼久沒有新畫面就當作串流斷了，read() 回 None
    READ_TIMEOUT_S = 5.0

    def __init__(self, url: str = DEFAULT_URL, prefer_gstreamer: bool = True) -> None:
        self.url = url or self.DEFAULT_URL
        self.prefer_gstreamer = prefer_gstreamer
        self._cap = None
        self._thread: Optional[threading.Thread] = None
        self._cond = threading.Condition()
        self._frame: Optional[np.ndarray] = None
        self._seq = 0                # 擷取執行緒每拿到一格 +1
        self._taken = 0              # read() 上次交出去的 _seq
        self._running = False
        self._ended = False

    @staticmethod
    def gstreamer_available() -> bool:
        # 要看的是 OpenCV 編譯時有沒有開 GStreamer，不是 PyGObject 在不在：
        # pip 的 opencv-python 一律沒開，裝了 gi 也用不了 CAP_GSTREAMER。
        import re

        import cv2

        return bool(re.search(r"GStreamer:\s*YES", cv2.getBuildInformation()))

    def start(self) -> None:
        import cv2

        os.environ.setdefault(
            "OPENCV_FFMPEG_CAPTURE_OPTIONS",
            "rtsp_transport;tcp|buffer_size;102400|max_delay;100000|fflags;nobuffer",
        )
        cap = None
        if self.prefer_gstreamer and self.gstreamer_available():
            pipeline = (
                f"rtspsrc location={self.url} latency=10 protocols=tcp ! "
                "rtph265depay ! avdec_h265 ! videoconvert ! "
                "video/x-raw,format=BGR ! appsink drop=true max-buffers=1"
            )
            cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
            if not cap.isOpened():
                # 例如來源是 H.264 而不是 H.265，或缺 plugin：退回 FFmpeg。
                print("[rtsp] GStreamer pipeline 開不起來，改用 FFmpeg")
                cap.release()
                cap = None
        if cap is None:
            cap = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG)
        if not cap.isOpened():
            raise RuntimeError(f"無法連上 RTSP 來源: {self.url}")
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self._cap = cap
        self._frame = None
        self._seq = self._taken = 0
        self._running = True
        self._ended = False
        self._thread = threading.Thread(
            target=self._grab_loop, name="rtsp-grab", daemon=True)
        self._thread.start()

    def _grab_loop(self) -> None:
        cap = self._cap
        while self._running:
            ok, frame = cap.read()
            with self._cond:
                if not ok:
                    self._ended = True
                    self._cond.notify_all()
                    return
                self._frame = frame
                self._seq += 1
                self._cond.notify_all()

    def read(self) -> Optional[np.ndarray]:
        """等下一格新畫面（不會重複交出同一格）；串流結束或逾時回 None。"""
        if self._thread is None:
            raise RuntimeError("backend not started")
        with self._cond:
            got_new = self._cond.wait_for(
                lambda: self._seq != self._taken or self._ended or not self._running,
                timeout=self.READ_TIMEOUT_S)
            if not got_new or self._seq == self._taken:
                return None
            self._taken = self._seq
            return self._frame

    def stop(self) -> None:
        # 先等擷取執行緒結束再 release：VideoCapture 不能一邊 read 一邊 release
        self._running = False
        with self._cond:
            self._cond.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=self.READ_TIMEOUT_S)
            if self._thread.is_alive():
                print("[rtsp] 擷取執行緒未在時限內結束")
                return               # 還在 read 裡，不能 release；交給 daemon 收尾
        if self._cap is not None:
            self._cap.release()

    def release(self) -> None:
        self.stop()
        self._cap = None
