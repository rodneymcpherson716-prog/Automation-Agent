"""Win32 SendInput / titlebar ctypes structure definitions and input constants."""

import ctypes
import ctypes.wintypes as wt

F9 = 0x78
DOWN, UP, WHEEL = 0x0002, 0x0004, 0x0800
MOVE, ABSOLUTE, VIRTUAL = 0x0001, 0x8000, 0x4000


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ('dx', wt.LONG),
        ('dy', wt.LONG),
        ('mouseData', wt.DWORD),
        ('dwFlags', wt.DWORD),
        ('time', wt.DWORD),
        ('dwExtraInfo', ctypes.c_size_t),
    ]


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ('wVk', wt.WORD),
        ('wScan', wt.WORD),
        ('dwFlags', wt.DWORD),
        ('time', wt.DWORD),
        ('dwExtraInfo', ctypes.c_size_t),
    ]


class HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ('uMsg', wt.DWORD),
        ('wParamL', wt.WORD),
        ('wParamH', wt.WORD),
    ]


class INPUT_UNION(ctypes.Union):
    _fields_ = [
        ('mi', MOUSEINPUT),
        ('ki', KEYBDINPUT),
        ('hi', HARDWAREINPUT),
    ]


class INPUT(ctypes.Structure):
    _fields_ = [
        ('type', wt.DWORD),
        ('data', INPUT_UNION),
    ]


class TITLEBARINFO(ctypes.Structure):
    _fields_ = [
        ('cbSize', wt.DWORD),
        ('rcTitleBar', wt.RECT),
        ('rgstate', wt.DWORD * 6),
    ]
