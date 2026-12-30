"""Modern Alice desktop window: Chat / Memory / Debug views + animated voice orb.

Single rule preserved: the UI only LISTENS to `ServiceContainer` signals and sends
user input exclusively through `svc.handle_user_input(text, "typed")`.
"""
from __future__ import annotations

import html
import math
from datetime import datetime
from typing import Dict, List

from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QColor, QKeySequence, QPainter, QPen, QRadialGradient
from PyQt5.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QMainWindow,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QShortcut,
    QSpinBox,
    QSplitter,
    QTabWidget,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

STYLE = """
QMainWindow, #Root { background: #070A10; color: #E2E8F0; }
QWidget { background: transparent; color: #E2E8F0; font-family: 'Segoe UI', 'Inter', sans-serif; font-size: 13px; }

#HeaderBar, #StatusBar, #Card, #MetricCard {
    background: #0D131F;
    border: 1px solid #1C2638;
    border-radius: 12px;
}

#AppTitle { font-size: 18px; font-weight: 700; color: #F8FAFC; letter-spacing: 0.4px; }
#PersonaBadge {
    background: #132A2E;
    color: #5EEAD4;
    border: 1px solid #1F4E54;
    border-radius: 9px;
    padding: 2px 8px;
    font-size: 11px;
    font-weight: 600;
}
#StatusPillOnline {
    background: #0F2922;
    color: #6EE7B7;
    border: 1px solid #1B4D3E;
    border-radius: 10px;
    padding: 3px 10px;
    font-size: 11px;
    font-weight: 600;
}
#StatusPillOffline {
    background: #2B1F0F;
    color: #FCD34D;
    border: 1px solid #5C3D14;
    border-radius: 10px;
    padding: 3px 10px;
    font-size: 11px;
    font-weight: 600;
}
#StatusPillPending {
    background: #131C2B;
    color: #94A3B8;
    border: 1px solid #243247;
    border-radius: 10px;
    padding: 3px 10px;
    font-size: 11px;
    font-weight: 600;
}

#PartialBanner {
    background: #0F2329;
    border: 1px solid #1E4954;
    border-radius: 8px;
    color: #7DD3FC;
    padding: 6px 12px;
    font-style: italic;
}

#MetricTitle { color: #94A3B8; font-size: 11px; font-weight: 600; }
#MetricValue { color: #F1F5F9; font-size: 16px; font-weight: 700; }
#SectionTitle { color: #CBD5E1; font-size: 12px; font-weight: 700; letter-spacing: 0.3px; }
#MutedText { color: #94A3B8; font-size: 12px; }

QTabWidget::pane { border: none; background: transparent; }
QTabBar::tab {
    background: #0D131F;
    color: #94A3B8;
    border: 1px solid #1C2638;
    padding: 7px 18px;
    border-radius: 9px;
    margin-right: 6px;
    font-weight: 600;
}
QTabBar::tab:hover { color: #E2E8F0; border-color: #2B3B55; }
QTabBar::tab:selected {
    background: #0F766E;
    color: #F8FAFC;
    border-color: #14B8A6;
}

QLineEdit, QTextBrowser, QPlainTextEdit, QListWidget, QComboBox, QSpinBox, QDoubleSpinBox {
    background: #0B111C;
    border: 1px solid #1C2638;
    border-radius: 10px;
    padding: 8px 10px;
    selection-background-color: #0F766E;
}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus { border-color: #14B8A6; }
QComboBox::drop-down { border: none; width: 22px; }
QComboBox QAbstractItemView {
    background: #0D131F;
    border: 1px solid #243247;
    selection-background-color: #0F766E;
    color: #E2E8F0;
}
QCheckBox::indicator {
    width: 16px;
    height: 16px;
    border-radius: 4px;
    border: 1px solid #334155;
    background: #0B111C;
}
QCheckBox::indicator:checked { background: #0F766E; border-color: #14B8A6; }
QListWidget::item { padding: 6px 8px; border-radius: 6px; }
QListWidget::item:selected { background: #13383B; color: #5EEAD4; }
QListWidget::item:hover { background: #131C2B; }
QPlainTextEdit { font-family: 'Cascadia Mono', 'Consolas', monospace; font-size: 12px; }

QPushButton {
    background: #0F766E;
    border: 1px solid #14B8A6;
    border-radius: 9px;
    padding: 8px 15px;
    color: #F8FAFC;
    font-weight: 600;
}
QPushButton:hover { background: #14B8A6; }
QPushButton:pressed { background: #0D5F59; }
QPushButton:disabled {
    background: #131C2B;
    border-color: #1E293B;
    color: #475569;
}

QPushButton#SecondaryBtn {
    background: #131C2B;
    border: 1px solid #243247;
    color: #CBD5E1;
}
QPushButton#SecondaryBtn:hover { background: #1C293D; border-color: #364B68; color: #F8FAFC; }

QPushButton#DangerBtn {
    background: #3A161A;
    border: 1px solid #7F1D1D;
    color: #FCA5A5;
}
QPushButton#DangerBtn:hover { background: #5B1C22; border-color: #DC2626; color: #FFFFFF; }

QPushButton#ChipBtn {
    background: #0F172A;
    border: 1px solid #223047;
    border-radius: 14px;
    padding: 5px 12px;
    color: #93C5FD;
    font-size: 12px;
    font-weight: 500;
}
QPushButton#ChipBtn:hover { background: #17253B; border-color: #38BDF8; color: #E0F2FE; }

QProgressBar {
    background: #162033;
    border: 1px solid #1F2D45;
    height: 8px;
    border-radius: 4px;
}
QProgressBar::chunk {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #0EA5E9, stop:1 #2DD4BF);
    border-radius: 3px;
}

QSplitter::handle { background: #1C2638; width: 2px; margin: 0 2px; border-radius: 1px; }
QScrollArea { background: transparent; border: none; }
QScrollBar:vertical {
    background: #070A10;
    width: 8px;
    margin: 2px 0;
    border-radius: 4px;
}
QScrollBar::handle:vertical {
    background: #1F2D45;
    min-height: 24px;
    border-radius: 4px;
}
QScrollBar::handle:vertical:hover { background: #2D4366; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background: none; }
"""

QUICK_PROMPTS = (
    ("Good morning", "good morning"),
    ("CPU status", "how is my cpu"),
    ("Reminders", "list my reminders"),
    ("5m timer", "set a timer for 5 minutes"),
)


def _esc(text: str) -> str:
    return html.escape(text).replace("\n", "<br>")


class VoiceOrb(QWidget):
    """Lightweight QPainter animated orb reflecting Alice's live voice/pipeline state."""

    _PALETTE = {
        "idle": (QColor("#14B8A6"), QColor("#0F766E")),
        "listening": (QColor("#38BDF8"), QColor("#0284C7")),
        "thinking": (QColor("#FBBF24"), QColor("#D97706")),
        "speaking": (QColor("#34D399"), QColor("#059669")),
    }

    def __init__(self, size: int = 38, parent=None):
        super().__init__(parent)
        self.setFixedSize(size, size)
        self._phase = 0.0
        self._level = 0.0
        self._state = "idle"
        self._timer = QTimer(self)
        self._timer.setInterval(50)
        self._timer.timeout.connect(self._step)
        self._timer.start()

    def set_state(self, state: str) -> None:
        state = state.lower()
        if "speak" in state:
            self._state = "speaking"
        elif "think" in state or "generat" in state or "tool" in state:
            self._state = "thinking"
        elif "listen" in state:
            self._state = "listening"
        else:
            self._state = "idle"
        self.update()

    def set_level(self, level: float) -> None:
        self._level = max(0.0, min(1.0, float(level)))
        if self._level > 0.08 and self._state == "idle":
            self._state = "listening"
        self.update()

    def _step(self) -> None:
        speed = 0.20 if self._state in ("speaking", "thinking") else 0.08
        self._phase = (self._phase + speed) % (2.0 * math.pi)
        self.update()

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        cx, cy = w / 2.0, h / 2.0
        core_col, edge_col = self._PALETTE.get(self._state, self._PALETTE["idle"])

        pulse = 0.5 + 0.5 * math.sin(self._phase)
        energy = self._level if self._state in ("listening", "speaking") else (0.35 * pulse)
        base_r = min(w, h) * 0.30
        glow_r = min(w, h) * (0.42 + 0.07 * energy)

        grad = QRadialGradient(cx, cy, glow_r)
        outer = QColor(core_col)
        outer.setAlpha(155 if self._state != "idle" else 90)
        fade = QColor(edge_col)
        fade.setAlpha(0)
        grad.setColorAt(0.0, outer)
        grad.setColorAt(1.0, fade)
        p.setBrush(grad)
        p.setPen(Qt.NoPen)
        p.drawEllipse(int(cx - glow_r), int(cy - glow_r), int(2 * glow_r), int(2 * glow_r))

        if self._state == "thinking":
            ring_pen = QPen(core_col, 2)
            p.setPen(ring_pen)
            p.setBrush(Qt.NoBrush)
            start = int((self._phase / (2.0 * math.pi)) * 360 * 16)
            r = base_r + 4
            p.drawArc(int(cx - r), int(cy - r), int(2 * r), int(2 * r), start, 130 * 16)

        p.setBrush(core_col)
        p.setPen(Qt.NoPen)
        r_core = base_r * (0.92 + 0.14 * energy)
        p.drawEllipse(int(cx - r_core), int(cy - r_core), int(2 * r_core), int(2 * r_core))
        p.end()


class MainWindow(QMainWindow):
    def __init__(self, svc):
        super().__init__()
        self.svc = svc
        self.setWindowTitle("Alice — Local Voice Assistant")
        self.resize(1040, 740)
        self.setMinimumSize(780, 560)
        self.setStyleSheet(STYLE)
        self._streaming = False
        self._busy = False
        self._last_assistant_text = ""
        self._cached_facts: List[dict] = []
        self._cached_notes: List[dict] = []
        self._cached_episodes: List[dict] = []
        self._metric_labels: Dict[str, QLabel] = {}

        root = QWidget()
        root.setObjectName("Root")
        root.setAttribute(Qt.WA_StyledBackground, True)
        root_lay = QVBoxLayout(root)
        root_lay.setContentsMargins(14, 14, 14, 12)
        root_lay.setSpacing(10)

        # Header
        root_lay.addWidget(self._build_header())

        # Tabs
        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_chat(), "Chat")
        self.tabs.addTab(self._build_memory(), "Memory")
        self.tabs.addTab(self._build_settings(), "Settings")
        self.tabs.addTab(self._build_debug(), "Debug")
        self.tabs.currentChanged.connect(lambda i: self.refresh_memory() if i == 1 else None)
        root_lay.addWidget(self.tabs, 1)

        # Bottom status bar
        root_lay.addWidget(self._build_status_bar())
        self.setCentralWidget(root)

        # Shortcuts
        QShortcut(QKeySequence("Escape"), self, activated=self.svc.cancel_response)
        QShortcut(QKeySequence("Ctrl+M"), self, activated=self._toggle_mic)
        QShortcut(QKeySequence("Ctrl+L"), self, activated=self.clear_chat_view)

        # Restore recent conversation history
        for turn in svc.memory.get_recent_turns(30):
            if turn.role == "user":
                self._on_user_message(turn.content, "typed")
            elif turn.role == "assistant":
                self._on_chunk(turn.content)
                self._finish_reply()
        self.input.setFocus()

        # Connect signals
        p, v = svc.ai_pipeline, svc.voice
        svc.user_message.connect(self._on_user_message)
        svc.status_changed.connect(self._on_status_changed)
        svc.notification.connect(self._append_system)
        if hasattr(svc, "llm_status"):
            svc.llm_status.connect(self._on_llm_status)

        p.chunk_ready.connect(self._on_chunk)
        p.response_done.connect(self._on_done)
        p.error.connect(lambda m: self._append_system(f"Warning: {m}"))
        p.tool_used.connect(lambda n, r: self.log.appendPlainText(f"[tool] {n} -> {r}"))
        p.context_built.connect(lambda c: self.log.appendPlainText(f"[context]\n{c}\n"))
        p.state_changed.connect(self._on_pipeline_state)

        v.partial_transcript.connect(self._on_partial)
        v.level.connect(self._on_audio_level)
        v.status.connect(self._on_status_changed)
        v.listening_changed.connect(self._on_listening_changed)
        if hasattr(v, "tts_started"):
            v.tts_started.connect(lambda: self.orb.set_state("speaking"))
        if hasattr(v, "tts_finished"):
            v.tts_finished.connect(lambda: self.orb.set_state("idle"))

        svc.memory.memory_added.connect(lambda _d: self.refresh_memory() if self._mem_visible() else None)

        self._tick = QTimer(self)
        self._tick.timeout.connect(self._update_stats)
        self._tick.start(2000)
        self._update_stats()

    # ── header & footer ──
    def _build_header(self) -> QFrame:
        bar = QFrame()
        bar.setObjectName("HeaderBar")
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(14, 10, 14, 10)
        lay.setSpacing(10)

        self.orb = VoiceOrb(size=38)
        title = QLabel("Alice")
        title.setObjectName("AppTitle")
        persona_name = getattr(getattr(self.svc, "cfg", None), "persona", "jarvis").upper()
        self.persona_badge = QLabel(persona_name)
        self.persona_badge.setObjectName("PersonaBadge")

        self.llm_pill = QLabel("● Connecting…")
        self.llm_pill.setObjectName("StatusPillPending")

        self.speak_btn = QPushButton("Voice On" if getattr(self.svc, "speak_typed", True) else "Voice Off")
        self.speak_btn.setObjectName("SecondaryBtn")
        self.speak_btn.setToolTip("Toggle spoken replies for typed messages")
        self.speak_btn.clicked.connect(self._toggle_speak_replies)

        lay.addWidget(self.orb)
        lay.addWidget(title)
        lay.addWidget(self.persona_badge)
        lay.addStretch(1)
        lay.addWidget(self.llm_pill)
        lay.addWidget(self.speak_btn)
        return bar

    def _build_status_bar(self) -> QFrame:
        bar = QFrame()
        bar.setObjectName("StatusBar")
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(12, 8, 12, 8)
        lay.setSpacing(10)

        self.status = QLabel("Starting…")
        self.status.setObjectName("MutedText")

        self.level = QProgressBar()
        self.level.setRange(0, 100)
        self.level.setTextVisible(False)
        self.level.setFixedWidth(130)

        self.mic_btn = QPushButton("Mic On")
        self.mic_btn.setToolTip("Toggle microphone (Ctrl+M)")
        self.mic_btn.clicked.connect(self._toggle_mic)

        lay.addWidget(self.status, 1)
        lay.addWidget(self.level)
        lay.addWidget(self.mic_btn)
        return bar

    # ── chat ──
    def _build_chat(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 4, 0, 0)
        lay.setSpacing(8)

        self.chat = QTextBrowser()
        self.chat.setOpenExternalLinks(False)

        self.partial_lbl = QLabel("")
        self.partial_lbl.setObjectName("PartialBanner")
        self.partial_lbl.setVisible(False)

        chips = QHBoxLayout()
        chips.setSpacing(6)
        hint = QLabel("Quick:")
        hint.setObjectName("MutedText")
        chips.addWidget(hint)
        for label, prompt in QUICK_PROMPTS:
            btn = QPushButton(label)
            btn.setObjectName("ChipBtn")
            btn.clicked.connect(lambda _checked=False, p=prompt: self.svc.handle_user_input(p, "typed"))
            chips.addWidget(btn)
        chips.addStretch(1)
        self.copy_reply_btn = QPushButton("Copy Reply")
        self.copy_reply_btn.setObjectName("SecondaryBtn")
        self.copy_reply_btn.setToolTip("Copy Alice's latest reply")
        self.copy_reply_btn.clicked.connect(
            lambda: QApplication.clipboard().setText(self._last_assistant_text)
        )
        self.regen_btn = QPushButton("Regenerate")
        self.regen_btn.setObjectName("SecondaryBtn")
        self.regen_btn.setToolTip("Regenerate response to last message")
        self.regen_btn.clicked.connect(self._regenerate_last)
        clear_btn = QPushButton("Clear")
        clear_btn.setObjectName("SecondaryBtn")
        clear_btn.setToolTip("Clear chat view (Ctrl+L)")
        clear_btn.clicked.connect(self.clear_chat_view)
        chips.addWidget(self.copy_reply_btn)
        chips.addWidget(self.regen_btn)
        chips.addWidget(clear_btn)

        self.input = QLineEdit()
        self.input.setPlaceholderText("Message Alice… (or say \"Alice, …\")  •  Esc to stop")
        self.input.returnPressed.connect(self._send)

        self.send_btn = QPushButton("Send")
        self.send_btn.clicked.connect(self._send)

        self.stop_btn = QPushButton("Stop")
        self.stop_btn.setObjectName("DangerBtn")
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self.svc.cancel_response)

        row = QHBoxLayout()
        row.setSpacing(8)
        row.addWidget(self.input, 1)
        row.addWidget(self.send_btn)
        row.addWidget(self.stop_btn)

        lay.addWidget(self.chat, 1)
        lay.addWidget(self.partial_lbl)
        lay.addLayout(chips)
        lay.addLayout(row)
        return w

    def clear_chat_view(self) -> None:
        self.chat.clear()
        self._streaming = False

    def _regenerate_last(self) -> None:
        if hasattr(self.svc, "regenerate_last"):
            self.svc.regenerate_last()

    def _timestamp(self) -> str:
        return datetime.now().strftime("%H:%M")

    def _send(self) -> None:
        text = self.input.text().strip()
        if text:
            self.input.clear()
            self.svc.handle_user_input(text, "typed")

    def _append(self, html_str: str) -> None:
        self.chat.append(html_str)
        sb = self.chat.verticalScrollBar()
        sb.setValue(sb.maximum())

    def _append_system(self, text: str) -> None:
        self._append(
            f'<p style="color:#FBBF24; margin:4px 0; padding:6px 10px; '
            f'border-left:3px solid #D97706;">{_esc(text)}</p>'
        )

    def _on_user_message(self, text: str, source: str) -> None:
        self._finish_reply()
        self.partial_lbl.setVisible(False)
        label = "Voice" if source == "voice" else "You"
        ts = self._timestamp()
        self._append(
            f'<p style="color:#E0F2FE; margin:6px 0; padding:6px 10px; '
            f'border-left:3px solid #38BDF8;">'
            f'<b style="color:#7DD3FC;">{label}</b> '
            f'<span style="color:#64748B; font-size:11px;">{ts}</span><br>{_esc(text)}</p>'
        )

    def _on_chunk(self, piece: str) -> None:
        if not self._streaming:
            self._streaming = True
            self._last_assistant_text = ""
            self._set_busy(True)
            ts = self._timestamp()
            self.chat.append(
                f'<p style="color:#E2E8F0; margin:6px 0; padding:6px 10px; '
                f'border-left:3px solid #14B8A6;">'
                f'<b style="color:#5EEAD4;">Alice</b> '
                f'<span style="color:#64748B; font-size:11px;">{ts}</span><br></p>'
            )
        self._last_assistant_text += piece
        cur = self.chat.textCursor()
        cur.movePosition(cur.End)
        cur.insertText(piece)
        sb = self.chat.verticalScrollBar()
        sb.setValue(sb.maximum())

    def _finish_reply(self) -> None:
        self._streaming = False

    def _on_done(self) -> None:
        self._finish_reply()
        self._set_busy(False)
        if not self.partial_lbl.isVisible():
            self.orb.set_state("idle")

    def _set_busy(self, busy: bool) -> None:
        self._busy = busy
        self.stop_btn.setEnabled(busy)

    def _on_partial(self, text: str) -> None:
        t = text.strip()
        if t:
            self.partial_lbl.setText(f'Hearing: "{t}…"')
            self.partial_lbl.setVisible(True)
            self.status.setText(f"Listening: {t}…")
            self.orb.set_state("listening")
        else:
            self.partial_lbl.setVisible(False)

    def _on_audio_level(self, val: float) -> None:
        self.level.setValue(int(max(0.0, min(1.0, val)) * 100))
        self.orb.set_level(val)

    def _on_status_changed(self, text: str) -> None:
        self.status.setText(text)

    def _on_llm_status(self, online: bool, detail: str) -> None:
        if online:
            self.llm_pill.setText(f"● {detail}")
            self.llm_pill.setObjectName("StatusPillOnline")
        else:
            self.llm_pill.setText("● Offline (fast-path)")
            self.llm_pill.setObjectName("StatusPillOffline")
            self.llm_pill.setToolTip(detail)
        self.llm_pill.style().unpolish(self.llm_pill)
        self.llm_pill.style().polish(self.llm_pill)

    def _on_pipeline_state(self, state: str) -> None:
        self.state_lbl.setText(f"state: {state}")
        self.orb.set_state(state)
        self._set_busy(state.lower() in ("thinking", "generating", "streaming", "tool"))

    def _on_listening_changed(self, on: bool) -> None:
        self.mic_btn.setText("Mic On" if on else "Mic Off")
        self.mic_btn.setObjectName("" if on else "DangerBtn")
        self.mic_btn.style().unpolish(self.mic_btn)
        self.mic_btn.style().polish(self.mic_btn)
        if not on:
            self.partial_lbl.setVisible(False)
            self.level.setValue(0)
            self.orb.set_state("idle")

    def _toggle_mic(self) -> None:
        self.svc.voice.set_listening(not self.svc.voice.is_listening)

    def _toggle_speak_replies(self) -> None:
        self.svc.speak_typed = not getattr(self.svc, "speak_typed", True)
        self.speak_btn.setText("Voice On" if self.svc.speak_typed else "Voice Off")

    # ── memory ──
    def _build_memory(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 4, 0, 0)
        lay.setSpacing(8)

        top = QHBoxLayout()
        self.mem_search = QLineEdit()
        self.mem_search.setPlaceholderText("Filter facts, notes, and episodes…")
        self.mem_search.textChanged.connect(self._render_memory_lists)
        refresh_btn = QPushButton("Refresh")
        refresh_btn.setObjectName("SecondaryBtn")
        refresh_btn.clicked.connect(self.refresh_memory)
        top.addWidget(self.mem_search, 1)
        top.addWidget(refresh_btn)

        self.facts = QListWidget()
        self.notes = QListWidget()
        self.episodes = QListWidget()
        for lw in (self.facts, self.notes, self.episodes):
            lw.setWordWrap(True)
            lw.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self._facts_hdr = QLabel("Facts (0)")
        self._notes_hdr = QLabel("Notes (0)")
        self._episodes_hdr = QLabel("Episodes (0)")
        for lbl in (self._facts_hdr, self._notes_hdr, self._episodes_hdr):
            lbl.setObjectName("SectionTitle")

        split = QSplitter(Qt.Horizontal)
        for hdr, lw in (
            (self._facts_hdr, self.facts),
            (self._notes_hdr, self.notes),
            (self._episodes_hdr, self.episodes),
        ):
            box = QFrame()
            box.setObjectName("Card")
            bl = QVBoxLayout(box)
            bl.setContentsMargins(10, 10, 10, 10)
            bl.addWidget(hdr)
            bl.addWidget(lw, 1)
            split.addWidget(box)

        forget = QPushButton("Forget selected fact / note")
        forget.setObjectName("DangerBtn")
        forget.clicked.connect(self._forget_selected)

        lay.addLayout(top)
        lay.addWidget(split, 1)
        lay.addWidget(forget)
        return w

    def _mem_visible(self) -> bool:
        tabs = self.centralWidget().findChild(QTabWidget)
        return bool(tabs and tabs.currentIndex() == 1)

    def refresh_memory(self) -> None:
        m = self.svc.memory
        self._cached_facts = list(m.list_facts())
        self._cached_notes = list(m.list_notes())
        self._cached_episodes = list(m.list_episodes())
        self._render_memory_lists()

    def _render_memory_lists(self) -> None:
        q = self.mem_search.text().strip().lower() if hasattr(self, "mem_search") else ""
        self.facts.clear()
        self.notes.clear()
        self.episodes.clear()

        facts = [f for f in self._cached_facts if not q or q in f"{f['predicate']} {f['object']}".lower()]
        notes = [n for n in self._cached_notes if not q or q in n["text"].lower()]
        episodes = [e for e in self._cached_episodes if not q or q in e["summary"].lower()]

        for f in facts:
            self.facts.addItem(f"{f['predicate']}: {f['object']}  ({f['confidence']:.2f})")
            self.facts.item(self.facts.count() - 1).setData(Qt.UserRole, f["id"])
        for n in notes:
            self.notes.addItem(n["text"])
            self.notes.item(self.notes.count() - 1).setData(Qt.UserRole, n["id"])
        for e in episodes:
            self.episodes.addItem(e["summary"])

        self._facts_hdr.setText(f"Facts ({len(facts)})")
        self._notes_hdr.setText(f"Notes ({len(notes)})")
        self._episodes_hdr.setText(f"Episodes ({len(episodes)})")

    def _forget_selected(self) -> None:
        m = self.svc.memory
        for it in self.facts.selectedItems():
            m.delete_fact(it.data(Qt.UserRole))
        for it in self.notes.selectedItems():
            m.delete_vector(it.data(Qt.UserRole))
        self.refresh_memory()

    # ── settings ──
    def _build_settings(self) -> QWidget:
        cfg = self.svc.cfg
        outer = QWidget()
        outer_lay = QVBoxLayout(outer)
        outer_lay.setContentsMargins(0, 4, 0, 0)
        outer_lay.setSpacing(8)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)

        card = QFrame()
        card.setObjectName("Card")
        form = QFormLayout(card)
        form.setContentsMargins(18, 16, 18, 16)
        form.setSpacing(10)

        self.set_persona = QComboBox()
        self.set_persona.addItems(["jarvis", "friday", "friend"])
        self.set_persona.setCurrentText(cfg.persona)

        self.set_honorific = QLineEdit(cfg.honorific)
        self.set_honorific.setPlaceholderText("Optional (e.g. sir)")

        self.set_ollama_url = QLineEdit(cfg.ollama_url)
        self.set_num_ctx = QSpinBox()
        self.set_num_ctx.setRange(512, 32768)
        self.set_num_ctx.setSingleStep(512)
        self.set_num_ctx.setValue(int(cfg.num_ctx))

        self.set_keep_alive = QLineEdit(cfg.keep_alive)
        self.set_keep_alive.setPlaceholderText("e.g. 2m, 10m, 30m")

        self.set_wake_mode = QComboBox()
        self.set_wake_mode.addItems(["name", "always"])
        self.set_wake_mode.setCurrentText(cfg.wake_mode)

        self.set_follow_up = QDoubleSpinBox()
        self.set_follow_up.setRange(0.0, 300.0)
        self.set_follow_up.setSuffix(" s")
        self.set_follow_up.setValue(float(cfg.follow_up_s))

        self.set_barge_in = QComboBox()
        self.set_barge_in.addItems(["auto", "headphones", "off"])
        self.set_barge_in.setCurrentText(cfg.barge_in)

        self.set_barge_ratio = QDoubleSpinBox()
        self.set_barge_ratio.setRange(1.0, 10.0)
        self.set_barge_ratio.setSingleStep(0.1)
        self.set_barge_ratio.setValue(float(cfg.barge_in_ratio))

        self.set_tts_speed = QDoubleSpinBox()
        self.set_tts_speed.setRange(0.5, 2.0)
        self.set_tts_speed.setSingleStep(0.05)
        self.set_tts_speed.setValue(float(cfg.tts_speed))

        self.set_end_silence = QSpinBox()
        self.set_end_silence.setRange(200, 5000)
        self.set_end_silence.setSingleStep(50)
        self.set_end_silence.setSuffix(" ms")
        self.set_end_silence.setValue(int(cfg.end_silence_ms))

        self.set_whisper_model = QLineEdit(cfg.whisper_model)
        self.set_speak_replies = QCheckBox("Speak replies to typed messages")
        self.set_speak_replies.setChecked(bool(cfg.speak_replies))

        form.addRow("Persona", self.set_persona)
        form.addRow("Honorific", self.set_honorific)
        form.addRow("Ollama URL", self.set_ollama_url)
        form.addRow("Context window (num_ctx)", self.set_num_ctx)
        form.addRow("Model keep-alive", self.set_keep_alive)
        form.addRow("Wake mode", self.set_wake_mode)
        form.addRow("Follow-up window", self.set_follow_up)
        form.addRow("Barge-in mode", self.set_barge_in)
        form.addRow("Barge-in ratio", self.set_barge_ratio)
        form.addRow("Voice speed", self.set_tts_speed)
        form.addRow("End-of-speech pause", self.set_end_silence)
        form.addRow("Whisper model", self.set_whisper_model)
        form.addRow("", self.set_speak_replies)

        scroll.setWidget(card)
        outer_lay.addWidget(scroll, 1)

        bottom = QHBoxLayout()
        self.settings_feedback = QLabel("Restart Alice for audio model or Whisper changes to take effect.")
        self.settings_feedback.setObjectName("MutedText")
        save_btn = QPushButton("Save Settings")
        save_btn.clicked.connect(self._save_settings)
        bottom.addWidget(self.settings_feedback, 1)
        bottom.addWidget(save_btn)
        outer_lay.addLayout(bottom)
        return outer

    def _save_settings(self) -> None:
        updates = {
            "persona": self.set_persona.currentText(),
            "honorific": self.set_honorific.text().strip(),
            "ollama_url": self.set_ollama_url.text().strip(),
            "num_ctx": int(self.set_num_ctx.value()),
            "keep_alive": self.set_keep_alive.text().strip() or "2m",
            "wake_mode": self.set_wake_mode.currentText(),
            "follow_up_s": float(self.set_follow_up.value()),
            "barge_in": self.set_barge_in.currentText(),
            "barge_in_ratio": float(self.set_barge_ratio.value()),
            "tts_speed": float(self.set_tts_speed.value()),
            "end_silence_ms": int(self.set_end_silence.value()),
            "whisper_model": self.set_whisper_model.text().strip() or "base.en",
            "speak_replies": bool(self.set_speak_replies.isChecked()),
        }
        errors = self.svc.update_settings(updates)
        if errors:
            self.settings_feedback.setStyleSheet("color: #FCA5A5;")
            self.settings_feedback.setText("Invalid settings: " + " | ".join(errors))
            return
        self.persona_badge.setText(updates["persona"].upper())
        self.speak_btn.setText("Voice On" if updates["speak_replies"] else "Voice Off")
        self.settings_feedback.setStyleSheet("color: #6EE7B7;")
        self.settings_feedback.setText("Saved to config.toml.")

    # ── debug ──
    def _build_debug(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 4, 0, 0)
        lay.setSpacing(8)

        grid = QGridLayout()
        grid.setSpacing(8)
        metric_keys = ("CPU", "RAM", "Model", "Memory", "Embedder", "STT", "TTS", "Timers")
        for idx, key in enumerate(metric_keys):
            card = QFrame()
            card.setObjectName("MetricCard")
            cl = QVBoxLayout(card)
            cl.setContentsMargins(12, 8, 12, 8)
            cl.setSpacing(2)
            t = QLabel(key)
            t.setObjectName("MetricTitle")
            v = QLabel("—")
            v.setObjectName("MetricValue")
            cl.addWidget(t)
            cl.addWidget(v)
            self._metric_labels[key] = v
            grid.addWidget(card, idx // 4, idx % 4)

        ctrl = QHBoxLayout()
        self.state_lbl = QLabel("state: idle")
        self.state_lbl.setObjectName("SectionTitle")
        self.stats_lbl = QLabel("")
        self.stats_lbl.setObjectName("MutedText")
        copy_btn = QPushButton("Copy Log")
        copy_btn.setObjectName("SecondaryBtn")
        copy_btn.clicked.connect(lambda: QApplication.clipboard().setText(self.log.toPlainText()))
        clr_btn = QPushButton("Clear Log")
        clr_btn.setObjectName("SecondaryBtn")
        clr_btn.clicked.connect(lambda: self.log.clear())
        ctrl.addWidget(self.state_lbl)
        ctrl.addStretch(1)
        ctrl.addWidget(copy_btn)
        ctrl.addWidget(clr_btn)

        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(2000)

        lay.addLayout(grid)
        lay.addLayout(ctrl)
        lay.addWidget(self.stats_lbl)
        lay.addWidget(self.log, 1)
        return w

    def _update_stats(self) -> None:
        try:
            stats = self.svc.stats()
            self.stats_lbl.setText("   ".join(f"{k}: {v}" for k, v in stats.items()))
            for k, lbl in self._metric_labels.items():
                if k in stats:
                    lbl.setText(str(stats[k]))
        except Exception:
            pass
