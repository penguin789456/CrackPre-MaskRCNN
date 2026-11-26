"""Tello 手動飛行操控。

把 manual-control-pygame.py 的操控邏輯搬進 GUI。按鍵配置刻意維持一致，
飛手不用重新學：

    ↑ ↓        前進 / 後退
    ← →        左移 / 右移
    W / S      上升 / 下降
    A / D      左轉 / 右轉
    T          起飛
    L          降落

與舊版的兩個差異，都是刻意的：

1. **RC 送出頻率從 125 Hz 降到 20 Hz。**
   舊版用 `pygame.time.set_timer(USEREVENT, 1000 // 120)`，等於每 8 ms 送一次
   `send_rc_control`。Tello SDK 建議 rc 指令不要超過 20 Hz，灌太快會塞爆
   指令通道，反而讓起飛／降落這類需要回應的指令被拖延。

2. **連線與 Tello 實例由這裡持有**，CaptureBackend 只負責讀影格。
   否則偵測執行緒與 UI 執行緒會各自建一個 Tello，搶同一個 UDP 埠。

安全性：本模組不會自動起飛。停止偵測時只把速度歸零讓它懸停，不會擅自降落——
自動降落在半空中可能比懸停更危險。要降落一律由使用者明確操作。

飛行狀態不能只靠自己送過的指令推算：Tello 會因為電量低等原因自行落地，
App 若不知道，之後的 land 會被拒（在地上送 land → error）、takeoff 鍵又不亮。
所以 `_poll_state` 每秒對照狀態封包的高度，連續回報 0 就判定已落地。
"""
from __future__ import annotations

from PySide6.QtCore import QObject, QTimer, Signal

from .sources import flush_responses, stop_frame_reader, streamoff_once

#: Tello SDK 建議的 rc 指令上限約 20 Hz
RC_INTERVAL_MS = 50

#: 狀態列更新頻率（讀的是狀態封包快取，不會送指令）
STATE_INTERVAL_MS = 1000

#: 飛行中連續幾次狀態封包看起來在地上，才判定機體已經（自行）落地。
#: 狀態封包 10 Hz、_poll_state 1 Hz。
LANDED_POLLS = 3

#: 「在地上」的判斷：h == 0 且 tof 不超過這個值。Tello 停在地面時 tof 約 10 cm，
#: 飛行中約等於高度 + 10；h 單獨看不可靠——地板沒紋理、光線差時飛行中也會
#: 回報 0（實測按了起飛卻被拒，就是這樣誤判的）。tof 讀到 6553 是量不到，
#: 也視為不在地上。
LANDED_TOF_CM = 30


DEFAULT_SPEED = 60


class TelloController(QObject):
    """持有 Tello 連線，維護速度狀態並定期送出 rc 指令。"""

    connected = Signal()
    disconnected = Signal()
    state_changed = Signal(str)      # 給狀態列顯示的文字
    error = Signal(str)              # 會彈窗；飛行中別用，彈窗會搶走鍵盤
    notice = Signal(str)             # 只在狀態列提示
    flying_changed = Signal(bool)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._tello = None
        self._flying = False
        self._ground_polls = 0       # 飛行中連續讀到高度 0 的次數
        self.speed = DEFAULT_SPEED

        self.left_right = 0
        self.for_back = 0
        self.up_down = 0
        self.yaw = 0

        self._rc_timer = QTimer(self)
        self._rc_timer.setInterval(RC_INTERVAL_MS)
        self._rc_timer.timeout.connect(self._send_rc)

        self._state_timer = QTimer(self)
        self._state_timer.setInterval(STATE_INTERVAL_MS)
        self._state_timer.timeout.connect(self._poll_state)

    # -- 連線 -------------------------------------------------------------

    @property
    def tello(self):
        return self._tello

    @property
    def is_connected(self) -> bool:
        return self._tello is not None

    @property
    def is_flying(self) -> bool:
        return self._flying

    # 方法名刻意不叫 connect / disconnect：QObject 本身就有這兩個 Qt API，
    # 覆蓋掉會讓 signal 的 .connect() 派送到錯的地方（實測會直接 TypeError）。
    def open_connection(self) -> None:
        """連上 Tello 並開啟影像串流。失敗會丟例外。"""
        if self._tello is not None:
            return
        from djitellopy import Tello

        tello = Tello()
        tello.connect()                 # 沒回應會丟例外
        tello.set_speed(10)
        streamoff_once(tello)           # 上次沒關乾淨的話先關掉
        tello.streamon()
        self._tello = tello
        self._state_timer.start()
        self.connected.emit()
        self._poll_state()

    def close_connection(self) -> None:
        self.stop_rc()
        self._state_timer.stop()
        tello, self._tello = self._tello, None
        if tello is not None:
            # 先收讀取執行緒，再 streamoff（順序理由見 stop_frame_reader）
            stop_frame_reader(tello)
            if tello.stream_on:         # 「停止」可能已經關過了
                streamoff_once(tello)
            # 不能直接丟給 end()：它會照 djitellopy 自己記的 is_flying 送 land，
            # 使用者選「保持懸停並中斷」時飛機照樣被降下來（實測 log 有）。
            # 兩個旗標清掉後 end() 就只剩清 drones 表，之後 __del__ 再呼叫一次
            # 也不會送任何指令（原本會在 sendto 之後 KeyError）。
            tello.is_flying = False
            tello.stream_on = False
            try:
                tello.end()
            except Exception:
                pass
        self._flying = False
        self._ground_polls = 0
        self.disconnected.emit()

    def _set_flying(self, flying: bool) -> None:
        self._flying = flying
        self._ground_polls = 0
        if self._tello is not None:
            # djitellopy 自己也記一份，end() 會拿它決定要不要送 land，保持同步
            self._tello.is_flying = flying
        self.flying_changed.emit(flying)

    # -- 飛行指令 ---------------------------------------------------------

    def takeoff(self) -> None:
        if self._tello is None:
            self.error.emit("尚未連線到 Tello")
            return
        if self._flying and not self._looks_landed():
            # 按鈕會 disable，但 T 快速鍵不會；空中送 takeoff 只會換來 error×3。
            # 狀態封包說它其實在地上就放行——這是落地判定沒抓到時的逃生口。
            self.notice.emit("已在飛行中，忽略起飛")
            return
        flush_responses(self._tello)
        try:
            self._tello.takeoff()
        except Exception as exc:
            # 飛機拒絕起飛多半是電量或溫度，把數字一起給使用者
            self.error.emit(f"起飛失敗: {exc}" + "\n\n" + self._health_text())
            return
        self._set_flying(True)
        self.start_rc()

    def land(self) -> None:
        if self._tello is None:
            return
        self.stop_rc()
        flush_responses(self._tello)
        try:
            self._tello.land()
        except Exception as exc:
            # 失敗不代表還在飛（最常見反而是它早就自己落地了）。狀態封包說在
            # 地上就直接標成落地；否則不動 _flying，把 rc 迴圈開回去讓飛手保有
            # 操控，再按一次 L 即可。不用 error：彈窗會搶鍵盤。
            if self._looks_landed():
                self._set_flying(False)
                self.notice.emit("降落指令被拒，但機體回報已在地面")
            else:
                self.notice.emit(f"降落指令被拒：{exc}")
                if self._flying:
                    self.start_rc()
            return
        self._set_flying(False)

    def emergency(self) -> None:
        """立刻切斷馬達。機體會直接墜落，只在必要時使用。"""
        if self._tello is None:
            return
        self.stop_rc()
        try:
            self._tello.emergency()
        except Exception as exc:
            self.error.emit(f"緊急停止失敗: {exc}")
        self._set_flying(False)

    # -- rc 迴圈 ----------------------------------------------------------

    def start_rc(self) -> None:
        if self._tello is not None and not self._rc_timer.isActive():
            self._rc_timer.start()

    def stop_rc(self) -> None:
        self._rc_timer.stop()
        self.reset_velocities()
        # 補送一次全零，避免它照著最後一筆速度繼續飄
        if self._tello is not None and self._flying:
            try:
                self._tello.send_rc_control(0, 0, 0, 0)
            except Exception:
                pass

    def reset_velocities(self) -> None:
        self.left_right = self.for_back = self.up_down = self.yaw = 0

    def _send_rc(self) -> None:
        if self._tello is None:
            return
        try:
            self._tello.send_rc_control(
                self.left_right, self.for_back, self.up_down, self.yaw)
        except Exception:
            # rc 是每 50 ms 一次的高頻指令，偶爾掉一次不值得洗版
            pass

    # -- 狀態封包 -----------------------------------------------------------
    # djitellopy 的 get_* 從狀態封包快取讀，不送指令、不阻塞。

    def _state_field(self, name: str):
        try:
            return self._tello.get_state_field(name)
        except Exception:
            return None

    def _looks_landed(self) -> bool:
        """狀態封包看起來是停在地上。判斷標準見 LANDED_TOF_CM。"""
        if self._tello is None:
            return False
        h = self._state_field("h")
        if h is None or h > 0:
            return False
        tof = self._state_field("tof")
        return tof is None or tof <= LANDED_TOF_CM

    def _health_text(self) -> str:
        bat = self._state_field("bat")
        temp = self._state_field("temph")
        return f"電量 {bat}%　溫度 {temp}°C"

    def _poll_state(self) -> None:
        if self._tello is None:
            return
        bat = self._state_field("bat")
        h = self._state_field("h")
        if bat is None or h is None:
            self.state_changed.emit("狀態讀取失敗")
            return
        self.state_changed.emit(f"電量 {bat}%　高度 {h} cm")

        # 對照實際狀態：機體自行落地（電量低保護等）App 才會知道
        if not self._flying:
            return
        self._ground_polls = self._ground_polls + 1 if self._looks_landed() else 0
        if self._ground_polls >= LANDED_POLLS:
            self.stop_rc()
            self._set_flying(False)
            self.notice.emit(
                f"機體已自行落地（{self._health_text()}），請確認後再起飛")

    # -- 鍵盤 -------------------------------------------------------------

    #: Qt key -> (欄位名, 倍率)
    def key_press(self, key) -> bool:
        """處理按下。有處理回 True。"""
        from PySide6.QtCore import Qt

        s = self.speed
        mapping = {
            Qt.Key_Up: ("for_back", s),
            Qt.Key_Down: ("for_back", -s),
            Qt.Key_Left: ("left_right", -s),
            Qt.Key_Right: ("left_right", s),
            Qt.Key_W: ("up_down", s),
            Qt.Key_S: ("up_down", -s),
            Qt.Key_A: ("yaw", -s),
            Qt.Key_D: ("yaw", s),
        }
        if key in mapping:
            field, value = mapping[key]
            setattr(self, field, value)
            return True
        # T / L 刻意不在這裡處理。起飛有前置條件（要先開影像串流）要檢查，
        # 那個檢查在 GUI 層；若這裡也接 T，快速鍵就會繞過檢查直接起飛。
        return False

    def key_release(self, key) -> bool:
        """處理放開：把對應軸歸零。"""
        from PySide6.QtCore import Qt

        groups = {
            Qt.Key_Up: "for_back", Qt.Key_Down: "for_back",
            Qt.Key_Left: "left_right", Qt.Key_Right: "left_right",
            Qt.Key_W: "up_down", Qt.Key_S: "up_down",
            Qt.Key_A: "yaw", Qt.Key_D: "yaw",
        }
        if key in groups:
            setattr(self, groups[key], 0)
            return True
        return False
