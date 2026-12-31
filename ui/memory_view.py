# ui/memory_view.py
from __future__ import annotations
import time
from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QScrollArea, QFrame, QLineEdit, QSplitter, QListWidget,
    QListWidgetItem, QTextEdit,
)
from PyQt5.QtCore import Qt, QTimer, pyqtSignal
from PyQt5.QtGui import QFont


class MemoryCard(QFrame):
    delete_requested = pyqtSignal(int)

    def __init__(self, mem: dict, parent=None):
        super().__init__(parent)
        self._id = mem["id"]
        self.setStyleSheet("""
            QFrame {
                background: #0F1A2E; border-radius: 8px;
                border: 1px solid rgba(255,255,255,0.06);
                margin: 2px;
            }
        """)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 8)

        # Speaker badge
        role_color = "#00C8C8" if mem.get("speaker") == "user" else "#7C3AED"
        badge = QLabel(mem.get("speaker", "?")[:8], self)
        badge.setFixedWidth(60)
        badge.setStyleSheet(f"""
            color: {role_color}; font-size: 9px; font-weight: bold;
            background: rgba(255,255,255,0.04); border-radius: 4px;
            padding: 2px 4px;
        """)
        layout.addWidget(badge)

        # Text
        text = QLabel(mem.get("text", "")[:120], self)
        text.setWordWrap(True)
        text.setStyleSheet("color: #CBD5E1; font-size: 11px;")
        layout.addWidget(text, stretch=1)

        # Score (if recalled)
        if "score" in mem:
            score_l = QLabel(f"{mem['score']:.2f}", self)
            score_l.setStyleSheet("color: #F59E0B; font-size: 10px; min-width: 35px;")
            layout.addWidget(score_l)

        # Timestamp
        ts = time.strftime("%m/%d %H:%M", time.localtime(mem.get("ts", 0)))
        ts_l = QLabel(ts, self)
        ts_l.setStyleSheet("color: rgba(255,255,255,0.2); font-size: 9px;")
        layout.addWidget(ts_l)

        # Delete (hidden for search results where id=0)
        del_btn = QPushButton("✕", self)
        del_btn.setFixedSize(20, 20)
        del_btn.setStyleSheet("""
            QPushButton { background: transparent; color: #EF4444; border: none; }
            QPushButton:hover { background: rgba(239,68,68,0.15); border-radius: 3px; }
        """)
        del_btn.clicked.connect(lambda: self.delete_requested.emit(self._id))
        del_btn.setVisible(self._id != 0)
        layout.addWidget(del_btn)


class MemoryView(QWidget):
    """Mode 3: Memory inspector, search, active memories panel."""

    def __init__(self, services, parent=None):
        super().__init__(parent)
        self._svc = services

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)

        # Header
        header = QHBoxLayout()
        title = QLabel("Memory Inspector", self)
        title.setStyleSheet("color: #E2E8F0; font-size: 18px; font-weight: bold;")
        header.addWidget(title)

        self._count_label = QLabel("0 memories", self)
        self._count_label.setStyleSheet("color: #64748B; font-size: 12px;")
        header.addWidget(self._count_label, alignment=Qt.AlignRight)
        layout.addLayout(header)

        # Search bar
        self._search = QLineEdit(self)
        self._search.setPlaceholderText("Semantic search memories...")
        self._search.setStyleSheet("""
            QLineEdit {
                background: #111827; color: #E2E8F0;
                border: 1px solid rgba(255,255,255,0.08);
                border-radius: 6px; padding: 8px 12px; font-size: 12px;
            }
        """)
        self._search.returnPressed.connect(self._do_search)
        layout.addWidget(self._search)

        # Splitter: recent list | detail panel
        splitter = QSplitter(Qt.Horizontal)

        # Left: scrollable memory list
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setStyleSheet("QScrollArea { border: none; background: transparent; }")
        self._list_container = QWidget()
        self._list_layout = QVBoxLayout(self._list_container)
        self._list_layout.setAlignment(Qt.AlignTop)
        self._list_layout.setSpacing(4)
        scroll.setWidget(self._list_container)
        splitter.addWidget(scroll)

        # Right: active memories panel + reasoning
        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(8, 0, 0, 0)

        active_lbl = QLabel("Active Context", right)
        active_lbl.setStyleSheet("color: #94A3B8; font-size: 12px; font-weight: bold;")
        right_layout.addWidget(active_lbl)

        self._active_text = QTextEdit(right)
        self._active_text.setReadOnly(True)
        self._active_text.setStyleSheet("""
            QTextEdit {
                background: #0A0B10; color: #94E2CD;
                border: 1px solid rgba(0,200,200,0.1);
                border-radius: 6px; font-size: 11px; padding: 8px;
            }
        """)
        right_layout.addWidget(self._active_text, stretch=1)

        reasoning_lbl = QLabel("Last Reasoning", right)
        reasoning_lbl.setStyleSheet("color: #94A3B8; font-size: 12px; font-weight: bold;")
        right_layout.addWidget(reasoning_lbl)

        self._reasoning_text = QTextEdit(right)
        self._reasoning_text.setReadOnly(True)
        self._reasoning_text.setStyleSheet("""
            QTextEdit {
                background: #0A0B10; color: #A78BFA;
                border: 1px solid rgba(124,58,237,0.1);
                border-radius: 6px; font-size: 11px; padding: 8px;
            }
        """)
        right_layout.addWidget(self._reasoning_text, stretch=1)
        splitter.addWidget(right)

        splitter.setSizes([600, 400])
        layout.addWidget(splitter, stretch=1)

        # Refresh timer
        self._refresh_timer = QTimer(self)
        self._refresh_timer.timeout.connect(self.refresh)
        self._refresh_timer.start(5000)
        self.refresh()

    # ------------------------------------------------------------------
    def refresh(self):
        mm = self._svc.memory
        recent = mm.get_recent(30)
        self._count_label.setText(f"{mm.count_memories()} memories")
        self._populate(recent)

    def on_memory_added(self, mem: dict):
        card = MemoryCard(mem)
        card.delete_requested.connect(self._delete_memory)
        self._list_layout.insertWidget(0, card)

    def update_active_context(self, context_text: str):
        self._active_text.setPlainText(context_text)

    def update_reasoning(self, reasoning: str):
        self._reasoning_text.setPlainText(reasoning)

    def _populate(self, memories: list[dict]):
        # Clear existing
        while self._list_layout.count():
            item = self._list_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        for mem in memories:
            card = MemoryCard(mem)
            card.delete_requested.connect(self._delete_memory)
            self._list_layout.addWidget(card)

    def _do_search(self):
        query = self._search.text().strip()
        if not query:
            self.refresh()
            return
        raw = self._svc.memory.recall(query, top_k=20)
        # recall() returns RetrievedMemory objects; convert to dicts for _populate
        results = [
            {
                "id": 0,           # RetrievedMemory has no DB id; 0 disables delete
                "speaker": m.memory_type,
                "text": m.text,
                "ts": m.ts,
                "score": m.score,
            }
            for m in raw
        ]
        self._populate(results)

    def _delete_memory(self, mem_id: int):
        self._svc.memory.delete_memory(mem_id)
        self.refresh()