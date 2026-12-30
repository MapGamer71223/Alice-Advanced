import logging
import os
import sys

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")      # CTranslate2 + numpy/MKL both ship OpenMP; avoid the Windows 'already initialized' crash

from PyQt5.QtWidgets import QApplication

from service_container import ServiceContainer
from ui.main_window import MainWindow

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s %(name)s: %(message)s")


def _hook(exc_type, exc, tb):
    if issubclass(exc_type, KeyboardInterrupt):
        sys.__excepthook__(exc_type, exc, tb)
        return
    logging.error("Uncaught exception", exc_info=(exc_type, exc, tb))


def main() -> int:
    sys.excepthook = _hook
    app = QApplication(sys.argv)
    services = ServiceContainer()
    window = MainWindow(services)
    app.aboutToQuit.connect(services.stop)
    services.start()
    window.show()
    app._svc, app._win = services, window
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())
