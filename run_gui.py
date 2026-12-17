# run_gui.py
import sys
import os

# --- Указываем путь к плагинам Qt для текущего venv ---
# Путь строится относительно папки venv в вашем проекте
qt_plugin_path = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "venv", "Lib", "site-packages", "PyQt5", "Qt5", "plugins", "platforms"
)
os.environ['QT_QPA_PLATFORM_PLUGIN_PATH'] = qt_plugin_path
# ---------------------------------------------------

from gui.app import main

if __name__ == "__main__":
    main()