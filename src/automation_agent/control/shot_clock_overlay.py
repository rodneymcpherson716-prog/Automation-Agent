"""Always-on-top, non-focusing 90-second visual shot clock overlay (Monitor 1 corner)."""

import sys
import threading
import time


class ShotClockOverlay:
    """Display a live visual countdown on Monitor 1 without stealing focus from the game."""

    def __init__(self, *, x=24, y=24):
        self.x = int(x)
        self.y = int(y)
        self._lock = threading.Lock()
        self._deadline = None
        self._limit = None
        self._label = 'Waiting for tee / shot...'
        self._closed = threading.Event()
        self._thread = None

    def start(self):
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, name='ShotClockOverlay', daemon=True)
        self._thread.start()

    def update(self, *, deadline=None, limit=None, hole=None, shot=None, status=None):
        with self._lock:
            self._deadline = deadline
            if limit is not None:
                self._limit = limit
            if status:
                self._label = status
            elif hole is not None and shot is not None:
                self._label = f'Hole {hole} · Shot {shot}'

    def close(self):
        self._closed.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)

    def _run(self):
        try:
            import tkinter as tk
        except Exception:
            return
        try:
            root = tk.Tk()
            root.title('Shot Clock')
            root.overrideredirect(True)
            root.attributes('-topmost', True)
            root.configure(bg='#111827')
            root.geometry(f'220x88+{self.x}+{self.y}')
            if sys.platform == 'win32':
                try:
                    import ctypes
                    hwnd = root.winfo_id()
                    GWL_EXSTYLE = -20
                    WS_EX_NOACTIVATE = 0x08000000
                    WS_EX_TOOLWINDOW = 0x00000080
                    style = ctypes.windll.user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
                    ctypes.windll.user32.SetWindowLongW(
                        hwnd, GWL_EXSTYLE, style | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW
                    )
                except Exception:
                    pass
            title = tk.Label(root, text='SHOT CLOCK', font=('Segoe UI', 9, 'bold'),
                             fg='#9CA3AF', bg='#111827')
            title.pack(pady=(6, 0))
            clock_var = tk.StringVar(value='--s')
            clock_lbl = tk.Label(root, textvariable=clock_var, font=('Segoe UI', 24, 'bold'),
                                 fg='#34D399', bg='#111827')
            clock_lbl.pack()
            sub_var = tk.StringVar(value=self._label)
            sub_lbl = tk.Label(root, textvariable=sub_var, font=('Segoe UI', 9),
                               fg='#D1D5DB', bg='#111827')
            sub_lbl.pack(pady=(0, 6))

            def tick():
                if self._closed.is_set():
                    root.destroy()
                    return
                with self._lock:
                    deadline = self._deadline
                    limit = self._limit
                    label = self._label
                sub_var.set(label)
                if deadline is not None:
                    rem = max(0.0, deadline - time.perf_counter())
                    clock_var.set(f'{int(rem + 0.999):02d}s')
                    color = '#34D399' if rem > 30 else '#FBBF24' if rem > 15 else '#F87171'
                    clock_lbl.configure(fg=color)
                elif limit:
                    clock_var.set(f'{int(limit):02d}s')
                    clock_lbl.configure(fg='#9CA3AF')
                else:
                    clock_var.set('--s')
                    clock_lbl.configure(fg='#9CA3AF')
                root.after(200, tick)

            root.after(100, tick)
            root.mainloop()
        except Exception:
            return
