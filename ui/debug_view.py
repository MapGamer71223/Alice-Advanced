# ui/debug_view.py
from __future__ import annotations
import logging
from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QTextEdit, QCheckBox, QFrame,
)
from PyQt5.QtCore import Qt, pyqtSignal, QObject
from PyQt5.QtGui import QColor, QTextCursor, QFont


class QtLogHandler(logging.Handler, QObject):
    """Logging handler that emits Qt signals."""
    log_record = pyqtSignal(str, int)   # message, levelno

    def __init__(self):
        logging.Handler.__init__(self)
        QObject.__init__(self)

    def emit(self, record: logging.LogRecord):
        msg = self.format(record)
        self.log_record.emit(msg, record.levelno)


class SystemStatusPanel(QFrame):
    """Shows CPU/RAM/GPU/model load status."""

    def __init__(self, services, parent=None):
        super().__init__(parent)
        self.setStyleSheet("""
            QFrame { background: #0F1A2E; border-radius: 8px;
                     border: 1px solid rgba(255,255,255,0.06); }
        """)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(12, 8, 12, 8)

        self._labels: dict[str, QLabel] = {}
        for key in ["CPU", "RAM", "VRAM", "Model", "Backend"]:
            lbl = QLabel(f"{key}: —", self)
            lbl.setStyleSheet("color: #64748B; font-size: 10px;")
            layout.addWidget(lbl)
            self._labels[key] = lbl

        self._svc = services

    def update_stats(self, stats: dict):
        for k, v in stats.items():
            if k in self._labels:
                self._labels[k].setText(f"{k}: {v}")


class DebugView(QWidget):
    """Mode 2: Full log stream + system status."""

    LEVEL_COLORS = {
        logging.DEBUG:    "#475569",
        logging.INFO:     "#94A3B8",
        logging.WARNING:  "#F59E0B",
        logging.ERROR:    "#EF4444",
        logging.CRITICAL: "#FF0000",
    }

    def __init__(self, services, parent=None):
        super().__init__(parent)
        self._svc = services

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        # System status
        self.status_panel = SystemStatusPanel(services, self)
        layout.addWidget(self.status_panel)

        # Toolbar
        toolbar = QHBoxLayout()
        self._level_checks = {}
        for level_name in ["DEBUG", "INFO", "WARNING", "ERROR"]:
            cb = QCheckBox(level_name, self)
            cb.setChecked(level_name in ("INFO", "WARNING", "ERROR"))
            cb.setStyleSheet("color: #94A3B8; font-size: 10px;")
            cb.stateChanged.connect(self._apply_filter)
            toolbar.addWidget(cb)
            self._level_checks[level_name] = cb

        toolbar.addStretch()
        clear_btn = QPushButton("Clear", self)
        clear_btn.setStyleSheet("""
            QPushButton { background: #1E293B; color: #94A3B8;
                          border: 1px solid rgba(255,255,255,0.06);
                          border-radius: 4px; padding: 4px 10px; font-size: 10px; }
        """)
        clear_btn.clicked.connect(self._clear)
        toolbar.addWidget(clear_btn)
        layout.addLayout(toolbar)

        # Log area
        self._log = QTextEdit(self)
        self._log.setReadOnly(True)
        self._log.setFont(QFont("JetBrains Mono", 10))
        self._log.setStyleSheet("""
            QTextEdit { background: #050710; color: #475569;
                        border: 1px solid rgba(255,255,255,0.04);
                        border-radius: 6px; padding: 8px; }
        """)
        layout.addWidget(self._log, stretch=1)

        # Wire log handler
        self._handler = QtLogHandler()
        self._handler.setFormatter(logging.Formatter(
            "[%(asctime)s] %(name)s %(levelname)s: %(message)s",
            datefmt="%H:%M:%S"
        ))
        self._handler.log_record.connect(self._on_log)
        logging.getLogger().addHandler(self._handler)

    def _on_log(self, msg: str, levelno: int):
        color = self.LEVEL_COLORS.get(levelno, "#475569")
        self._log.moveCursor(QTextCursor.End)
        self._log.insertHtml(f'<span style="color:{color};">{msg}</span><br>')
        self._log.moveCursor(QTextCursor.End)

    def _apply_filter(self):
        min_level = logging.DEBUG
        for name, cb in self._level_checks.items():
            if cb.isChecked():
                min_level = min(min_level, getattr(logging, name))
        self._handler.setLevel(min_level)

    def _clear(self):
        self._log.clear()