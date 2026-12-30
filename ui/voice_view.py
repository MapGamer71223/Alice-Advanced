# ui/voice_view.py
from __future__ import annotations
from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QLabel, QProgressBar, QPushButton, QHBoxLayout,
)
from PyQt5.QtCore import Qt, QTimer, QPropertyAnimation, QEasingCurve
from PyQt5.QtGui import QFont, QMovie
import random


class VoiceOrb(QLabel):
    """
    Animated circular orb that pulses with speech activity.
    CSS animation via QPropertyAnimation on a custom opacity property.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(180, 180)
        self.setAlignment(Qt.AlignCenter)
        self._state = "idle"
        self._pulse_timer = QTimer(self)
        self._pulse_timer.timeout.connect(self._pulse)
        self._level = 0.0

        self.setStyleSheet(self._style_for("idle"))

    def set_state(self, state: str):
        """state: idle | listening | thinking | speaking"""
        self._state = state
        self.setStyleSheet(self._style_for(state))
        if state in ("listening", "speaking"):
            self._pulse_timer.start(80)
        else:
            self._pulse_timer.stop()

    def set_level(self, level: float):
        self._level = max(0.0, min(1.0, level))

    def _pulse(self):
        # random micro-animation via margin shift
        noise = random.uniform(-2, 2) + self._level * 8
        self.setContentsMargins(int(noise), int(noise), int(noise), int(noise))

    def _style_for(self, state: str) -> str:
        colors = {
            "idle":      ("rgba(20,30,50,0.8)",  "#1A2035",  "none"),
            "listening": ("rgba(0,180,200,0.15)", "#00C8C8",  "0 0 30px rgba(0,200,200,0.4)"),
            "thinking":  ("rgba(100,50,200,0.15)","#7C3AED",  "0 0 30px rgba(124,58,237,0.4)"),
            "speaking":  ("rgba(0,200,100,0.15)", "#10B981",  "0 0 30px rgba(16,185,129,0.4)"),
        }
        bg, border, shadow = colors.get(state, colors["idle"])
        return f"""
            QLabel {{
                background: {bg};
                border: 2px solid {border};
                border-radius: 90px;
                box-shadow: {shadow};
            }}
        """


class VoiceView(QWidget):
    """Mode 1: Voice → Voice (also supports text input)."""

    def __init__(self, services, parent=None):
        super().__init__(parent)
        self._svc = services

        layout = QVBoxLayout(self)
        layout.setAlignment(Qt.AlignCenter)
        layout.setSpacing(24)

        # Orb
        self.orb = VoiceOrb(self)
        layout.addWidget(self.orb, alignment=Qt.AlignCenter)

        # Status label
        self.status = QLabel("Say something...", self)
        self.status.setStyleSheet("color: #94A3B8; font-size: 14px;")
        self.status.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.status)

        # Live transcript
        self.transcript = QLabel("", self)
        self.transcript.setStyleSheet("""
            color: #E2E8F0; font-size: 16px; font-style: italic;
            padding: 8px 24px;
        """)
        self.transcript.setAlignment(Qt.AlignCenter)
        self.transcript.setWordWrap(True)
        layout.addWidget(self.transcript)

        # Controls
        ctrl = QHBoxLayout()
        self.stop_btn = QPushButton("⬛ Stop", self)
        self.stop_btn.clicked.connect(self._on_stop)
        self.stop_btn.setStyleSheet("""
            QPushButton {
                background: #7F1D1D; color: #FCA5A5;
                border: 1px solid #991B1B; border-radius: 8px;
                padding: 8px 20px; font-size: 12px;
            }
            QPushButton:hover { background: #991B1B; }
        """)
        ctrl.addWidget(self.stop_btn)
        layout.addLayout(ctrl)

    # ------------------------------------------------------------------
    def on_partial(self, text: str):
        self.transcript.setText(f'"{text}"')
        self.orb.set_state("listening")
        self.status.setText("Listening...")

    def on_tts_start(self):
        self.orb.set_state("speaking")
        self.status.setText("Speaking...")
        self.transcript.clear()

    def on_tts_end(self):
        self.orb.set_state("listening")
        self.status.setText("Say something...")

    def _on_stop(self):
        self._svc.voice.interrupt_tts()