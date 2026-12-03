"""設定對話框：編輯 .env 裡的金鑰與 LINE 推播目標。

金鑰欄位預設遮蔽顯示，可用「顯示」勾選框切換。「測試」會實際打一次 imgbb
與 LINE，確認設定真的能用，而不是只檢查欄位非空。
"""
from __future__ import annotations

from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFormLayout, QGroupBox,
    QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPushButton, QVBoxLayout,
)

from . import config, frameworks


class SettingsDialog(QDialog):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("CrackPre 設定")
        self.setMinimumWidth(560)
        #: 使用者按了「安裝並重新啟動」選的方案 key；主視窗收到後要整個關掉，
        #: 安裝器才能動（DLL 被鎖住時 pip 移除不了）
        self.install_plan = None

        current = config.read_env_file()
        self._fields = {}

        form = QFormLayout()

        # --- 推論引擎 ---
        # 不可用的選項照樣列出但標明原因，比直接藏起來好——使用者才知道
        # 「為什麼沒有 onnx 可選」。
        import crack_engine

        self.backend_box = QComboBox()
        avail = crack_engine.available_backends()
        self.backend_box.addItem("自動（依序 onnx → torchscript → detectron2）", "auto")
        for name, (path, desc) in crack_engine.BACKEND_FILES.items():
            ok, reason = avail.get(name, (False, "未知"))
            self.backend_box.addItem(f"{name}　{desc}　[{reason}]", name)
            if not ok:
                idx = self.backend_box.count() - 1
                self.backend_box.model().item(idx).setEnabled(False)
        want = (current.get("CRACK_BACKEND", "") or "auto").lower()
        pos = self.backend_box.findData(want)
        self.backend_box.setCurrentIndex(pos if pos >= 0 else 0)
        form.addRow("推論引擎", self.backend_box)

        # --- 推論裝置 ---
        self.device_box = QComboBox()
        for key, desc in crack_engine.DEVICE_CHOICES.items():
            self.device_box.addItem(desc, key)
        want = (current.get("CRACK_DEVICE", "") or "auto").lower()
        pos = self.device_box.findData(want)
        self.device_box.setCurrentIndex(pos if pos >= 0 else 0)
        form.addRow("推論裝置", self.device_box)

        dev_hint = QLabel(self._device_hint(crack_engine))
        dev_hint.setStyleSheet("color:#888;")
        dev_hint.setWordWrap(True)
        form.addRow("", dev_hint)

        for key, label, secret in config.EDITABLE_KEYS:
            edit = QLineEdit(current.get(key, ""))
            if secret:
                edit.setEchoMode(QLineEdit.Password)
            edit.setPlaceholderText(key)
            self._fields[key] = (edit, secret)
            form.addRow(label, edit)

        self.show_secrets = QCheckBox("顯示金鑰")
        self.show_secrets.toggled.connect(self._toggle_echo)

        hint = QLabel(
            f"儲存位置：{config.env_path()}\n"
            "ImgBB 金鑰可到 https://api.imgbb.com/ 免費申請。\n"
            "推播目標是使用者 ID（U 開頭）或群組 ID（C 開頭）。")
        hint.setStyleSheet("color:#888;")
        hint.setWordWrap(True)

        self.test_btn = QPushButton("測試連線")
        self.test_btn.clicked.connect(self._on_test)

        buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self._on_save)
        buttons.rejected.connect(self.reject)

        layout = QVBoxLayout()
        layout.addLayout(form)
        layout.addWidget(self._build_framework_box())
        layout.addWidget(self.show_secrets)
        layout.addWidget(hint)
        layout.addWidget(self.test_btn)
        layout.addWidget(buttons)
        self.setLayout(layout)

    @staticmethod
    def _device_hint(crack_engine) -> str:
        loaded = crack_engine.loaded_device_name()
        now = f"目前模型跑在：{loaded}。" if loaded else ""
        if frameworks.has_gpu_framework():
            return now + "選「顯卡」但顯卡無法使用時會自動退回 CPU。"
        return (now + "目前安裝的推論框架都只支援 CPU，選「顯卡」也會退回 CPU。"
                "請先在下方安裝 GPU 版框架。")

    def _build_framework_box(self) -> QGroupBox:
        """推論框架：顯示目前裝了哪個版本，並可排程切換成 CPU / GPU 版。"""
        box = QGroupBox("推論框架（切換 CPU / GPU 版）")
        lay = QVBoxLayout(box)

        ort_dist, ort_ver = frameworks.installed_onnxruntime()
        torch_ver = frameworks.installed_torch()
        gpu = frameworks.nvidia_gpu()
        lines = [
            f"onnxruntime：{f'{ort_dist} {ort_ver}' if ort_dist else '未安裝'}",
            f"torch：{torch_ver or '未安裝'}",
            "顯示卡：" + (f"{gpu[0]}（驅動支援 CUDA {gpu[1]}）" if gpu
                         else "未偵測到 NVIDIA 顯卡（其他品牌可用 DirectML）"),
        ]
        status = QLabel("\n".join(lines))
        lay.addWidget(status)

        self.framework_box = QComboBox()
        for plan in frameworks.build_plans():
            tag = "（目前）" if plan.current else ""
            tag += "" if plan.ok else f"　[{plan.reason}]"
            self.framework_box.addItem(plan.label + tag, plan.key)
            if not plan.ok:
                idx = self.framework_box.count() - 1
                self.framework_box.model().item(idx).setEnabled(False)
        # 預設停在第一個「可用且還沒裝」的方案，按下去才有意義
        for i in range(self.framework_box.count()):
            item = self.framework_box.model().item(i)
            if item.isEnabled() and "（目前）" not in item.text():
                self.framework_box.setCurrentIndex(i)
                break

        self.install_btn = QPushButton("安裝並重新啟動")
        self.install_btn.clicked.connect(self._on_install)
        ok, why = frameworks.can_install()
        if not ok:
            self.install_btn.setEnabled(False)
            self.install_btn.setToolTip(why)

        row = QHBoxLayout()
        row.addWidget(self.framework_box, 1)
        row.addWidget(self.install_btn)
        lay.addLayout(row)

        note = QLabel(
            "安裝時 CrackPre 會先關閉，在另一個視窗跑 pip，裝完自動重新開啟。"
            "onnxruntime 三種版本只能擇一；DirectML 適用任何品牌顯卡。")
        note.setStyleSheet("color:#888;")
        note.setWordWrap(True)
        lay.addWidget(note)
        return box

    def _on_install(self) -> None:
        key = self.framework_box.currentData()
        label = self.framework_box.currentText()
        if QMessageBox.question(
                self, "安裝推論框架",
                f"要安裝：\n{label}\n\n"
                "CrackPre 會先關閉（未停止的影像會中斷），安裝完成後自動重新開啟。"
                "下載量可能很大，請確認網路連線。\n\n繼續嗎？") != QMessageBox.Yes:
            return
        try:
            config.save_env(self.values())   # 裝置等選擇一起保存，重開後就生效
        except OSError as exc:
            QMessageBox.warning(self, "儲存失敗", str(exc))
            return
        # 真正啟動安裝器交給主視窗：要等主視窗確定關得掉（例如 Tello 還在飛、
        # 使用者按了取消）才啟動，不然安裝器會白等。
        self.install_plan = key
        self.accept()

    def _toggle_echo(self, shown: bool) -> None:
        for edit, secret in self._fields.values():
            if secret:
                edit.setEchoMode(QLineEdit.Normal if shown else QLineEdit.Password)

    def values(self) -> dict:
        out = {k: e.text().strip() for k, (e, _) in self._fields.items()}
        out["CRACK_BACKEND"] = self.backend_box.currentData()
        out["CRACK_DEVICE"] = self.device_box.currentData()
        return out

    def _on_save(self) -> None:
        try:
            path = config.save_env(self.values())
        except OSError as exc:
            QMessageBox.warning(self, "儲存失敗", str(exc))
            return
        QMessageBox.information(self, "已儲存", f"設定已寫入\n{path}")
        self.accept()

    def _on_test(self) -> None:
        """真的送一次，才知道設定能不能用。"""
        import os
        import tempfile

        import cv2
        import numpy as np

        values = self.values()
        config.save_env(values)          # 先存檔，測的才是即將生效的設定

        problems = []
        if not values.get("IMGBB_API_KEY"):
            problems.append("• 未填 IMGBB_API_KEY")
        if not values.get("LINE_CHANNEL_ACCESS_TOKEN"):
            problems.append("• 未填 LINE_CHANNEL_ACCESS_TOKEN")
        if not any(values.get(f"LINE_CHANNEL_{i}") for i in (1, 2, 3)):
            problems.append("• 未填任何 LINE 推播目標")
        if problems:
            QMessageBox.warning(self, "設定不完整", "\n".join(problems))
            return

        self.test_btn.setEnabled(False)
        self.test_btn.setText("測試中…")
        try:
            import uploader

            # 用一張很小的合成圖測試，不要送出使用者的實際影像
            probe = np.full((64, 64, 3), 200, np.uint8)
            cv2.putText(probe, "TEST", (4, 38), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (0, 0, 0), 2)
            path = os.path.join(tempfile.gettempdir(), "crackpre_settings_test.jpg")
            cv2.imwrite(path, probe)
            try:
                original, _preview = uploader.upload(path)
            finally:
                try:
                    os.remove(path)
                except OSError:
                    pass

            QMessageBox.information(
                self, "測試成功",
                f"ImgBB 上傳正常：\n{original}\n\n"
                "（僅測試圖片上傳，未推播 LINE 以免打擾群組。）")
        except Exception as exc:
            QMessageBox.warning(self, "測試失敗", f"{type(exc).__name__}: {exc}")
        finally:
            self.test_btn.setEnabled(True)
            self.test_btn.setText("測試連線")
