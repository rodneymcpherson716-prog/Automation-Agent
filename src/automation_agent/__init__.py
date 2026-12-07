"""Modular package layout for the Automation Agent runtime."""

from automation_agent.control.win32_structs import (
    ABSOLUTE,
    DOWN,
    F9,
    HARDWAREINPUT,
    INPUT,
    INPUT_UNION,
    KEYBDINPUT,
    MOUSEINPUT,
    MOVE,
    TITLEBARINFO,
    UP,
    VIRTUAL,
    WHEEL,
)
from automation_agent.vision.motion import MotionEvidence
from automation_agent.vision.session import Session

__all__ = [
    'ABSOLUTE',
    'DOWN',
    'F9',
    'HARDWAREINPUT',
    'INPUT',
    'INPUT_UNION',
    'KEYBDINPUT',
    'MOUSEINPUT',
    'MOVE',
    'MotionEvidence',
    'Session',
    'TITLEBARINFO',
    'UP',
    'VIRTUAL',
    'WHEEL',
]
