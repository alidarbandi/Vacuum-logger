import sys
import os
from datetime import datetime, timedelta

import numpy as np
import mss
import pytesseract
import cv2
from PIL import Image
import matplotlib
matplotlib.use('Qt5Agg')
from matplotlib.figure import Figure
import matplotlib.dates as mdates

from PyQt5.QtWidgets import (
    QApplication, QWidget, QLabel, QLineEdit, QHBoxLayout,
    QVBoxLayout, QMainWindow
)
from PyQt5.QtCore import QTimer

from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas

LOGFILE = "vacuum_log.csv"
DEFAULT_YMIN = 1e-6
DEFAULT_YMAX = 5e-3
DEFAULT_XSEC = 120
DEFAULT_SAMPLING_INTERVAL = 1  # Default 1 second
DEFAULT_XTICK = 60  # Default x-axis tick interval (seconds)

def select_region():
    print("Draw a box around the number. Press ENTER or SPACE when done.")
    img = np.array(mss.mss().grab(mss.mss().monitors[0]))[...,:3]
    img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    x, y, w, h = cv2.selectROI("Select vacuum region", img_bgr, False, False)
    cv2.destroyAllWindows()
    if w > 0 and h > 0:
        print(f"Selected region: x={x}, y={y}, w={w}, h={h}")
        return int(x), int(y), int(w), int(h)
    else:
        raise Exception("No region selected")

def read_number(x, y, w, h):
    with mss.mss() as sct:
        shot = sct.grab({'left': x, 'top': y, 'width': w, 'height': h})
    img = Image.frombytes('RGB', (w, h), shot.rgb)
    gray = img.convert('L')
    text = pytesseract.image_to_string(gray, config='--psm 7')
    text = text.strip().replace(' ', '').replace(',', '.').upper().replace('D', 'E')
    try:
        value = float(text)
        print(f"OCR: {value:.3e}")
        return value
    except Exception:
        print(f"OCR failed: '{text}'")
        return None

def log_value(val, t):
    with open(LOGFILE, "a") as f:
        f.write(f"{t.strftime('%Y-%m-%d %H:%M:%S')},{val:.4e}\n")
        f.flush()

def read_log():
    times, values = [], []
    if not os.path.exists(LOGFILE):
        return times, values
    with open(LOGFILE, 'r') as f:
        for line in f:
            try:
                t_str, v_str = line.strip().split(',')
                t = datetime.strptime(t_str, '%Y-%m-%d %H:%M:%S')
                v = float(v_str)
                times.append(t)
                values.append(v)
            except Exception:
                continue
    return times, values

class PlotWidget(FigureCanvas):
    def __init__(self, parent=None):
        self.fig = Figure(figsize=(8, 4))
        self.ax = self.fig.add_subplot(111)
        super().__init__(self.fig)
        self.setParent(parent)
        self.line, = self.ax.plot([], [], '-', label="Vacuum level")
        self.ax.set_yscale('log')
        self.ax.set_xlabel("Time")
        self.ax.set_ylabel("Vacuum level")
        self.ax.set_title("Live Vacuum vs Time")
        self.ax.grid(True, which='both')
        self.ax.legend()
        self.fig.tight_layout()
        self.draw()

    def update_plot(self, times, values, ymin, ymax, xsecs, xtick):
        if not times:
            self.line.set_data([], [])
            self.ax.set_ylim(ymin, ymax)
            now = datetime.now()
            self.ax.set_xlim(now, now + timedelta(seconds=xsecs))
            self.draw()
            return
        cutoff = times[-1] - timedelta(seconds=xsecs)
        plot_ts = [t for t in times if t >= cutoff]
        plot_vs = [v for t, v in zip(times, values) if t >= cutoff]
        if not plot_ts:
            plot_ts = [times[-1]]
            plot_vs = [values[-1]]
        dates = mdates.date2num(plot_ts)
        self.line.set_data(dates, plot_vs)
        self.ax.set_xlim(dates[0], dates[0] + xsecs/86400)
        self.ax.set_ylim(ymin, ymax)
        # Dynamic x-axis tick interval
        try:
            if xtick < 1:
                xtick = 1
            if xtick < 60:
                locator = mdates.SecondLocator(interval=xtick)
            elif xtick < 3600:
                locator = mdates.MinuteLocator(interval=max(1, xtick // 60))
            else:
                locator = mdates.HourLocator(interval=max(1, xtick // 3600))
            self.ax.xaxis.set_major_locator(locator)
            fmt = mdates.DateFormatter('%H:%M:%S')
            self.ax.xaxis.set_major_formatter(fmt)
        except Exception:
            pass
        self.ax.relim()
        self.ax.autoscale_view()
        self.fig.autofmt_xdate()
        self.draw()

class ControlPanel(QWidget):
    def __init__(self, parent=None, y_min=DEFAULT_YMIN, y_max=DEFAULT_YMAX,
                 x_secs=DEFAULT_XSEC, sampling_interval=DEFAULT_SAMPLING_INTERVAL, xtick=DEFAULT_XTICK):
        super().__init__(parent)
        self.setWindowTitle("Vacuum Plot Controls")
        layout = QVBoxLayout()

        # Y-min input
        h1 = QHBoxLayout()
        h1.addWidget(QLabel("Y axis min:"))
        self.ymin_edit = QLineEdit(str(y_min))
        h1.addWidget(self.ymin_edit)
        layout.addLayout(h1)

        # Y-max input
        h2 = QHBoxLayout()
        h2.addWidget(QLabel("Y axis max:"))
        self.ymax_edit = QLineEdit(str(y_max))
        h2.addWidget(self.ymax_edit)
        layout.addLayout(h2)

        # X range input
        h3 = QHBoxLayout()
        h3.addWidget(QLabel("X axis window (sec):"))
        self.xsecs_edit = QLineEdit(str(x_secs))
        h3.addWidget(self.xsecs_edit)
        layout.addLayout(h3)

        # Sampling interval input
        h4 = QHBoxLayout()
        h4.addWidget(QLabel("Sampling interval (sec):"))
        self.sampling_edit = QLineEdit(str(sampling_interval))
        h4.addWidget(self.sampling_edit)
        layout.addLayout(h4)

        # X-tick input
        h5 = QHBoxLayout()
        h5.addWidget(QLabel("X-axis tick interval (sec):"))
        self.xtick_edit = QLineEdit(str(xtick))
        h5.addWidget(self.xtick_edit)
        layout.addLayout(h5)

        self.setLayout(layout)

    def get_values(self):
        try:
            ymin = float(self.ymin_edit.text())
        except Exception:
            ymin = DEFAULT_YMIN
        try:
            ymax = float(self.ymax_edit.text())
        except Exception:
            ymax = DEFAULT_YMAX
        try:
            xsecs = int(float(self.xsecs_edit.text()))
        except Exception:
            xsecs = DEFAULT_XSEC
        try:
            interval = int(float(self.sampling_edit.text()))
            if interval < 1:
                interval = 1
        except Exception:
            interval = DEFAULT_SAMPLING_INTERVAL
        try:
            xtick = int(float(self.xtick_edit.text()))
            if xtick < 1:
                xtick = 1
        except Exception:
            xtick = DEFAULT_XTICK
        return ymin, ymax, xsecs, interval, xtick

class MainWindow(QMainWindow):
    def __init__(self, region, app):
        super().__init__()
        self.setWindowTitle("Vacuum OCR Logger + Plotter")
        self.region = region
        self.app = app

        # Widgets
        self.controls = ControlPanel()
        self.plot = PlotWidget()

        # Layout
        widget = QWidget()
        layout = QHBoxLayout()
        layout.addWidget(self.controls)
        layout.addWidget(self.plot)
        widget.setLayout(layout)
        self.setCentralWidget(widget)

        # Data storage
        self.times = []
        self.values = []

        # Logging
        if os.path.exists(LOGFILE):
            os.remove(LOGFILE)

        # Timer for OCR+logging+plot update
        self.timer = QTimer()
        self.set_timer_interval()
        self.timer.timeout.connect(self.update_all)
        self.timer.start()

        # Robust closing
        self._already_closed = False

        # Check for changes in sampling interval every second
        self.check_timer = QTimer()
        self.check_timer.setInterval(1000)
        self.check_timer.timeout.connect(self.check_sampling_interval)
        self.check_timer.start()
        self.last_interval = self.controls.get_values()[3]  # sampling interval

    def set_timer_interval(self):
        interval = self.controls.get_values()[3]
        self.timer.setInterval(max(1, interval) * 1000)

    def check_sampling_interval(self):
        interval = self.controls.get_values()[3]
        if interval != self.last_interval:
            self.set_timer_interval()
            self.last_interval = interval

    def update_all(self):
        x, y, w, h = self.region
        val = read_number(x, y, w, h)
        now = datetime.now()
        if val is not None:
            log_value(val, now)
            self.times.append(now)
            self.values.append(val)
        times, values = read_log()
        ymin, ymax, xsecs, _, xtick = self.controls.get_values()
        self.plot.update_plot(times, values, ymin, ymax, xsecs, xtick)

    def closeEvent(self, event):
        if not self._already_closed:
            self.timer.stop()
            self.check_timer.stop()
            self._already_closed = True
        event.accept()
        self.app.quit()

def main():
    x, y, w, h = select_region()
    app = QApplication(sys.argv)
    win = MainWindow((x, y, w, h), app)
    win.show()
    app.lastWindowClosed.connect(app.quit)
    sys.exit(app.exec_())


pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

if __name__ == "__main__":
    main()
