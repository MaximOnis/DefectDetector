import sys
import os
import ctypes
import matplotlib
matplotlib.use("TkAgg")


from PyQt5.QtWidgets import QApplication
from PyQt5.QtGui import QIcon
from UI.ui_module import App

ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("defectdetector.app")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# RUN APPLICATION
app = QApplication(sys.argv)

app.setWindowIcon(QIcon(os.path.join(BASE_DIR,"eye-solid-full.svg")))

window = App()

window.show()

sys.exit(app.exec())
