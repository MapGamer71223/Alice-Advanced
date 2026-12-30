# ui/chat_view.py
from __future__ import annotations
import time
from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QTextEdit,
    QLineEdit, QPushButton, QScrollArea, QFrame, QLabel, QSizePolicy,
)
from PyQt5.QtCore import Qt, QTimer, pyqtSignal
from PyQt5.QtGui import QFont, QColor, QTextCursor


class MessageBubble(QFrame):
    """Single chat message bubble. Role: 'user' | 'alice'"""

    STYLES = {
        "user": """
            QFrame { background: #1A2035; border-radius: 12px;
                     border-top-right-radius: 2px; margin-left: 80px; }
            QLabel { color: #E2E8F0; font-size: 13px; padding: 4px; }
        """,
        "alice": """
            QFrame { background: #0F1A2E; border-radius: 12px;
                     border-top-left-radius: 2px; margin-right: 80px;
                     border: 1px solid rgba(0,200,200,0.12); }
            QLabel { color: #94E2CD; font-size: 13px; padding: 4px; }
        """,
    }

    def __init__(self, role: str, text: str = "", parent=None):
        super().__init__(parent)
        self.role = role
        self.setStyleSheet(self.STYLES.get(role, self.STYLES["alice"]))

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 8, 12, 8)

        self._label = QLabel(text, self)
        self._label.setWordWrap(True)
        self._label.setTextFormat(Qt.MarkdownText)
        self._label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Minimum)
        layout.addWidget(self._label)

        ts = QLabel(time.strftime("%H:%M"), self)
        ts.setStyleSheet("color: rgba(255,255,255,0.2); font-size: 9px;")
        ts.setAlignment(Qt.AlignRight if role == "user" else Qt.AlignLeft)
        layout.addWidget(ts)

    def set_text(self, text: str):
        self._label.setText(text)

    def append_text(self, chunk: str):
        self._label.setText(self._label.text() + chunk)


class ConversationHistory(QScrollArea):
    """
    Scrollable chat history. Owns all MessageBubble instances.
    Auto-scrolls to bottom unless user has manually scrolled up.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWidgetResizable(True)
        self.setStyleSheet("QScrollArea { border: none; background: transparent; }")
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        self._container = QWidget()
        self._container.setStyleSheet("background: transparent;")
        self._layout = QVBoxLayout(self._container)
        self._layout.setAlignment(Qt.AlignTop)
        self._layout.setSpacing(8)
        self._layout.addStretch()
        self.setWidget(self._container)

        self._user_scrolled = False
        self.verticalScrollBar().valueChanged.connect(self._on_scroll)
        self._current_alice_bubble: MessageBubble | None = None

    # ------------------------------------------------------------------
    def add_user_message(self, text: str):
        bubble = MessageBubble("user", text)
        self._layout.insertWidget(self._layout.count() - 1, bubble)
        self._auto_scroll()

    def start_alice_message(self) -> MessageBubble:
        bubble = MessageBubble("alice", "")
        self._layout.insertWidget(self._layout.count() - 1, bubble)
        self._current_alice_bubble = bubble
        return bubble

    def stream_chunk(self, chunk: str):
        if self._current_alice_bubble:
            self._current_alice_bubble.append_text(chunk)
            self._auto_scroll()

    def finish_alice_message(self):
        self._current_alice_bubble = None
        self._auto_scroll()

    # ------------------------------------------------------------------
    def _on_scroll(self, value: int):
        sb = self.verticalScrollBar()
        self._user_scrolled = value < sb.maximum() - 10

    def _auto_scroll(self):
        if not self._user_scrolled:
            QTimer.singleShot(0, lambda: self.verticalScrollBar().setValue(
                self.verticalScrollBar().maximum()
            ))


class InputBar(QWidget):
    submitted = pyqtSignal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)

        self._input = QLineEdit(self)
        self._input.setPlaceholderText("Message Alice...")
        self._input.setStyleSheet("""
            QLineEdit {
                background: #111827; color: #E2E8F0;
                border: 1px solid rgba(255,255,255,0.08);
                border-radius: 8px; padding: 10px 14px;
                font-size: 13px;
            }
            QLineEdit:focus { border-color: rgba(0,200,200,0.4); }
        """)
        self._input.returnPressed.connect(self._on_submit)
        layout.addWidget(self._input, stretch=1)

        self._btn = QPushButton("↑", self)
        self._btn.setFixedSize(40, 40)
        self._btn.setStyleSheet("""
            QPushButton {
                background: #00C8C8; color: #0A0B10;
                border: none; border-radius: 8px;
                font-size: 18px; font-weight: bold;
            }
            QPushButton:hover { background: #00E5E5; }
            QPushButton:disabled { background: #1A2035; color: #4A5568; }
        """)
        self._btn.clicked.connect(self._on_submit)
        layout.addWidget(self._btn)

    def _on_submit(self):
        text = self._input.text().strip()
        if text:
            self.submitted.emit(text)
            self._input.clear()

    def set_enabled(self, state: bool):
        self._input.setEnabled(state)
        self._btn.setEnabled(state)


class ChatView(QWidget):
    """Mode 0: Text → Text (and Text → Voice)."""

    def __init__(self, services, parent=None):
        super().__init__(parent)
        self._svc = services

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(0)

        self.history = ConversationHistory(self)
        layout.addWidget(self.history, stretch=1)

        self.input_bar = InputBar(self)
        self.input_bar.submitted.connect(self._on_user_submit)
        layout.addWidget(self.input_bar)

        self._alice_bubble: MessageBubble | None = None

    # ------------------------------------------------------------------
    def add_user_message(self, text: str):
        self.history.add_user_message(text)
        self.input_bar.set_enabled(False)
        self._alice_bubble = self.history.start_alice_message()

    def on_chunk(self, chunk: str):
        self.history.stream_chunk(chunk)

    def on_response_done(self):
        self.history.finish_alice_message()
        self.input_bar.set_enabled(True)

    def _on_user_submit(self, text: str):
        self.add_user_message(text)
        self._svc.ai_pipeline.submit(text)