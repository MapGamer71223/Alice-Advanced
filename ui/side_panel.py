# ui/side_panel.py
from __future__ import annotations
from PyQt5.QtWidgets import QWidget, QVBoxLayout, QPushButton, QLabel
from PyQt5.QtCore import Qt, pyqtSignal
from ui.modes import Mode


class NavButton(QPushButton):
    ACTIVE   = "background: rgba(0,200,200,0.15); color: #00C8C8; border-left: 2px solid #00C8C8;"
    INACTIVE = "background: transparent; color: #475569; border-left: 2px solid transparent;"

    def __init__(self, icon: str, label: str, mode: Mode, parent=None):
        super().__init__(f"{icon}\n{label}", parent)
        self.mode = mode
        self.setFixedSize(72, 64)
        self.setCheckable(False)
        self._set_active(False)

    def _set_active(self, active: bool):
        base = """
            QPushButton { border: none; border-radius: 0;
                          font-size: 9px; padding: 4px; }
        """
        extra = self.ACTIVE if active else self.INACTIVE
        self.setStyleSheet(base + f"QPushButton {{ {extra} }}")


class SidePanel(QWidget):
    mode_requested = pyqtSignal(Mode)

    NAV = [
        ("💬", "Chat",   Mode.CHAT),
        ("🎤", "Voice",  Mode.VOICE),
        ("🐛", "Debug",  Mode.DEBUG),
        ("🧠", "Memory", Mode.MEMORY),
    ]

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedWidth(72)
        self.setStyleSheet("background: #060810; border-right: 1px solid rgba(255,255,255,0.04);")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 16, 0, 16)
        layout.setSpacing(4)

        logo = QLabel("⬡", self)
        logo.setStyleSheet("color: #00C8C8; font-size: 22px; padding: 8px;")
        logo.setAlignment(Qt.AlignCenter)
        layout.addWidget(logo)
        layout.addSpacing(12)

        self._buttons: dict[Mode, NavButton] = {}
        for icon, label, mode in self.NAV:
            btn = NavButton(icon, label, mode, self)
            btn.clicked.connect(lambda checked, m=mode: self.mode_requested.emit(m))
            layout.addWidget(btn)
            self._buttons[mode] = btn

        layout.addStretch()

        # System status indicators at bottom
        self._mem_count = QLabel("0\nmem", self)
        self._mem_count.setStyleSheet("color: #334155; font-size: 8px;")
        self._mem_count.setAlignment(Qt.AlignCenter)
        layout.addWidget(self._mem_count)

    def set_active(self, mode: Mode):
        for m, btn in self._buttons.items():
            btn._set_active(m == mode)

    def update_mem_count(self, count: int):
        self._mem_count.setText(f"{count}\nmem")