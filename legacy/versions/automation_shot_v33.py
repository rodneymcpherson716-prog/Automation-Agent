
"""
AUTOMATION CONTROLLER - TIGERWOULD52
AUTOMATIC ONE SHOT V25

You open the target application yourself.
The bot never launches the target application or Microsoft Edge.

F8 = One automatic swing
F9 = Emergency stop
Ctrl+C = Stop from terminal

This version follows the RIGHT edge of the
green bar as it grows toward the accuracy mark.

The bot makes only ONE swing attempt.
"""

import ctypes
import ctypes.wintypes
import json
import re
import time

from collections import deque
from pathlib import Path

import cv2
import mss
import numpy as np
import pyautogui
import pytesseract


# ==================================================
# SETTINGS
# ==================================================

PLAYER = "Tigerwould52"
GAME_MODE = "SOLO"

ROOT = Path(__file__).resolve().parents[2]

TEMPLATE = ROOT / "swing_button.png"
CALIBRATION = ROOT / "automation_accuracy.json"
DEBUG = ROOT / "automation_debug"

MIN_SWING_SCORE = 0.83

BACKSWING_PIXELS = 140
BACKSWING_SECONDS = 0.80

# Give the green return bar more time.
RETURN_TIMEOUT = 4.0
POWER_TARGET = .985  # Changed per short shot; tee shots remain full power

VK_F8 = 0x77
VK_F9 = 0x78

user32 = ctypes.windll.user32

pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0


# ==================================================
# KEYBOARD
# ==================================================

def pressed(code):
    return bool(
        user32.GetAsyncKeyState(code) & 0x8000
    )


# ==================================================
# WINDOWS SETUP
# ==================================================

def setup():
    try:
        user32.SetProcessDpiAwarenessContext(
            ctypes.c_void_p(-4)
        )
    except Exception:
        try:
            user32.SetProcessDPIAware()
        except Exception:
            pass

    paths = [
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"
    ]

    for location in paths:
        if Path(location).is_file():
            pytesseract.pytesseract.tesseract_cmd = (
                location
            )
            break


# ==================================================
# FIND EXISTING TARGET APPLICATION WINDOW
# ==================================================

def find_wgt():
    results = []

    callback_type = ctypes.WINFUNCTYPE(
        ctypes.c_bool,
        ctypes.c_void_p,
        ctypes.c_void_p
    )

    def visit(hwnd, unused):
        if (
            user32.IsWindowVisible(hwnd)
            and not user32.IsIconic(hwnd)
        ):
            length = user32.GetWindowTextLengthW(
                hwnd
            )

            if length:
                title = ctypes.create_unicode_buffer(
                    length + 1
                )

                user32.GetWindowTextW(
                    hwnd,
                    title,
                    length + 1
                )

                if "wgt golf" in title.value.lower():
                    results.append(hwnd)

        return True

    user32.EnumWindows(
        callback_type(visit),
        0
    )

    return results[0] if results else None


def get_rect(hwnd):
    r = ctypes.wintypes.RECT()

    if not user32.GetWindowRect(
        hwnd,
        ctypes.byref(r)
    ):
        return None

    width = r.right - r.left
    height = r.bottom - r.top

    if width < 600 or height < 400:
        return None

    return {
        "left": r.left,
        "top": r.top,
        "width": width,
        "height": height
    }


def guard(hwnd):
    if pressed(VK_F9):
        raise KeyboardInterrupt("F9 stop")

    if user32.GetForegroundWindow() != hwnd:
        raise RuntimeError(
            "WGT lost focus. No more clicks."
        )


# ==================================================
# SCREEN CAPTURE
# ==================================================

def capture(sct, region):
    return np.asarray(
        sct.grab(region)
    )[:, :, :3].copy()


# ==================================================
# VERIFY TIGERWOULD52
# ==================================================

def verify_player(frame):
    height, width = frame.shape[:2]

    wanted = re.sub(
        r"[^a-z0-9]",
        "",
        PLAYER.lower()
    )

    areas = [
        (.825, .056, .911, .106),
        (.785, .045, .965, .118),
        (.72, .02, 1.0, .22)
    ]

    for x1, y1, x2, y2 in areas:
        patch = frame[
            int(height * y1):int(height * y2),
            int(width * x1):int(width * x2)
        ]

        if not patch.size:
            continue

        gray = cv2.cvtColor(
            patch,
            cv2.COLOR_BGR2GRAY
        )

        enlarged = cv2.resize(
            gray,
            None,
            fx=4,
            fy=4,
            interpolation=cv2.INTER_CUBIC
        )

        _, binary = cv2.threshold(
            enlarged,
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )

        for image in (
            enlarged,
            binary,
            255 - binary
        ):
            for mode in (7, 6, 11):
                try:
                    text = pytesseract.image_to_string(
                        image,
                        config=f"--psm {mode}"
                    )

                    clean = re.sub(
                        r"[^a-z0-9]",
                        "",
                        text.lower()
                    )

                    if wanted in clean:
                        return True

                except Exception:
                    pass

    return False


# ==================================================
# SWING BUTTON
# ==================================================

def swing_button(frame, template, rect):
    height, width = frame.shape[:2]

    ox = int(width * .55)
    oy = int(height * .45)

    area = frame[
        oy:int(height * .92),
        ox:
    ]

    gray = cv2.cvtColor(
        area,
        cv2.COLOR_BGR2GRAY
    )

    best_score = 0.0
    best_position = None

    for scale in (
        .65, .75, .85, .95,
        1.0, 1.05, 1.15,
        1.25, 1.35
    ):
        tw = round(
            template.shape[1] * scale
        )

        th = round(
            template.shape[0] * scale
        )

        if (
            min(tw, th) < 15
            or tw >= gray.shape[1]
            or th >= gray.shape[0]
        ):
            continue

        resized = cv2.resize(
            template,
            (tw, th),
            interpolation=cv2.INTER_AREA
        )

        if resized.std() < 5:
            continue

        result = cv2.matchTemplate(
            gray,
            resized,
            cv2.TM_CCOEFF_NORMED
        )

        _, score, _, location = (
            cv2.minMaxLoc(result)
        )

        if score > best_score:
            best_score = score

            best_position = (
                rect["left"] + ox
                + location[0] + tw // 2,

                rect["top"] + oy
                + location[1] + th // 2
            )

    return best_score, best_position


# ==================================================
# METER CAPTURE REGION
# ==================================================

def meter_rect(rect):
    width = rect["width"]
    height = rect["height"]

    return {
        "left": (
            rect["left"] + int(width * .12)
        ),
        "top": (
            rect["top"] + int(height * .940)
        ),
        "width": int(width * .82),
        "height": max(
            30,
            int(height * .055)
        )
    }


# ==================================================
# LOAD YOUR SAVED ACCURACY MARK
# ==================================================

def calibrated_target(rect, meter):
    if not CALIBRATION.is_file():
        raise RuntimeError(
            "Saved accuracy mark not found."
        )

    data = json.loads(
        CALIBRATION.read_text(
            encoding="utf-8"
        )
    )

    fraction = float(
        data["accuracy_x_fraction"]
    )

    if not .25 <= fraction <= .90:
        raise RuntimeError(
            "Accuracy mark outside meter area."
        )

    target = (
        round(fraction * rect["width"])
        -
        (meter["left"] - rect["left"])
    )

    if not 25 < target < meter["width"] - 25:
        raise RuntimeError(
            "Accuracy mark outside capture area."
        )

    return target


# ==================================================
# DETECT THE RIGHT EDGE OF THE GREEN BAR
# ==================================================

def green_edge(image, rect, meter):
    """
    Detect the fluorescent green bar growing
    from left to right during the return.

    Ignore the scenery and the yellow phase.
    """

    height = image.shape[0]

    patch = image[
        int(height * .35):int(height * .85),
        :
    ]

    if not patch.size:
        return None

    hsv = cv2.cvtColor(
        patch,
        cv2.COLOR_BGR2HSV
    )

    mask = cv2.inRange(
        hsv,
        (35, 65, 65),
        (95, 255, 255)
    )

    column_counts = np.count_nonzero(
        mask,
        axis=0
    )

    minimum = max(
        3,
        int(patch.shape[0] * .38)
    )

    filled = (
        column_counts >= minimum
    ).astype(np.uint8)

    kernel_width = max(
        5,
        int(rect["width"] * .006)
    )

    kernel = np.ones(
        (1, kernel_width),
        np.uint8
    )

    closed = cv2.morphologyEx(
        filled[None, :],
        cv2.MORPH_CLOSE,
        kernel
    )[0]

    coordinates = np.flatnonzero(
        closed
    )

    if len(coordinates) == 0:
        return None

    breaks = np.flatnonzero(
        np.diff(coordinates) > 1
    ) + 1

    runs = np.split(
        coordinates,
        breaks
    )

    # Only consider a colored bar beginning
    # near the left origin of the target application’s swing meter.

    offset = (
        meter["left"] - rect["left"]
    )

    anchor_min = (
        int(rect["width"] * .115) - offset
    )

    anchor_max = (
        int(rect["width"] * .185) - offset
    )

    minimum_length = max(
        10,
        int(rect["width"] * .010)
    )

    eligible = [
        run
        for run in runs
        if (
            anchor_min <= int(run[0]) <= anchor_max
            and len(run) >= minimum_length
        )
    ]

    if not eligible:
        return None

    longest = max(
        eligible,
        key=len
    )

    return int(longest[-1])


# ==================================================
# SAVE COLOR TRACKING RESULTS
# ==================================================

def save_trace(records, target):
    if not records:
        return

    DEBUG.mkdir(exist_ok=True)

    indices = np.linspace(
        0,
        len(records) - 1,
        min(15, len(records)),
        dtype=int
    )

    images = []

    for index in indices:
        elapsed, frame, edge = records[index]

        display = frame.copy()

        # White = saved accuracy mark.
        cv2.line(
            display,
            (target, 0),
            (target, display.shape[0] - 1),
            (255, 255, 255),
            2
        )

        # Red = detected green edge.
        if edge is not None:
            cv2.line(
                display,
                (edge, 0),
                (edge, display.shape[0] - 1),
                (0, 0, 255),
                2
            )

        cv2.putText(
            display,
            f"{elapsed:.2f}s edge={edge}",
            (5, 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            .35,
            (0, 255, 255),
            1
        )

        images.append(
            cv2.resize(
                display,
                (850, 75)
            )
        )

    output = cv2.vconcat(images)

    cv2.imwrite(
        str(DEBUG / "green_return_trace.png"),
        output
    )


# ==================================================


# POWER AND CLICK REPAIR V20B
def estimate_yellow_power(frame):
    if frame is None or frame.size == 0:
        return None

    h, w = frame.shape[:2]
    band = frame[int(h*.25):int(h*.90)]
    hsv = cv2.cvtColor(band, cv2.COLOR_BGR2HSV)

    blue = cv2.inRange(
        hsv, (85, 35, 55), (130, 255, 255)
    )

    threshold = max(3, int(band.shape[0]*.22))
    columns = np.arange(w)

    blue_x = np.flatnonzero(
        (np.count_nonzero(blue, axis=0) >= threshold)
        & (columns > w*.35)
        & (columns < w*.90)
    )

    if len(blue_x) < 15:
        return None

    blue_start = int(blue_x.min())

    b, g, r = [
        band[:, :, j].astype(np.float32)
        for j in range(3)
    ]

    yellow = (
        (hsv[:, :, 0] >= 15)
        & (hsv[:, :, 0] <= 43)
        & (hsv[:, :, 1] >= 65)
        & (r >= 34)
        & (r >= g*1.025)
        & (g >= b*1.45)
    )

    filled = (
        np.count_nonzero(yellow, axis=0)
        >= threshold
    )

    filled[:max(0, int(w*.02))] = False
    filled[blue_start:] = False

    x = np.flatnonzero(filled)

    if len(x) < max(12, int(w*.02)):
        return None

    runs = np.split(
        x,
        np.flatnonzero(np.diff(x) > 15) + 1
    )

    runs = [
        run for run in runs
        if len(run) >= max(12, int(w*.02))
    ]

    if not runs:
        return None

    bar = max(runs, key=len)
    left, right = int(bar[0]), int(bar[-1])

    if left > w*.30 or blue_start-left < w*.23:
        return None

    return float(np.clip(
        (right-left)/(blue_start-left),
        0, 1
    ))


# ONE AUTOMATIC SWING
# ==================================================


# SWING CIRCLE AND TEXT CHECK
_previous_swing_button = swing_button

def swing_button(frame, template, rect):
    score, position = _previous_swing_button(
        frame, template, rect
    )

    if position is not None and score >= MIN_SWING_SCORE:
        return score, position

    h, w = frame.shape[:2]
    x0, y0 = int(w*.74), int(h*.45)
    area = frame[y0:int(h*.90), x0:]

    if area.size == 0:
        return score, position

    gray = cv2.cvtColor(area, cv2.COLOR_BGR2GRAY)
    smooth = cv2.GaussianBlur(gray, (7, 7), 1.5)

    circles = cv2.HoughCircles(
        smooth, cv2.HOUGH_GRADIENT, 1.2,
        minDist=max(35, int(w*.035)),
        param1=115,
        param2=40,
        minRadius=int(w*.025),
        maxRadius=int(w*.055)
    )

    if circles is None:
        return score, position

    for cx, cy, radius in circles[0]:
        x, y = int(cx)+x0, int(cy)+y0
        r = int(radius)

        if not (
            .78*w < x < .97*w
            and .57*h < y < .85*h
        ):
            continue

        label = frame[
            max(0, y-int(.37*r)):min(h, y+int(.53*r)),
            max(0, x-int(.72*r)):min(w, x+int(.72*r))
        ]

        if not label.size:
            continue

        enlarged = cv2.resize(
            cv2.cvtColor(label, cv2.COLOR_BGR2GRAY),
            None, fx=5, fy=5,
            interpolation=cv2.INTER_CUBIC
        )

        word = re.sub(
            r"[^a-z]", "",
            pytesseract.image_to_string(
                enlarged, config="--psm 7"
            ).lower()
        )

        if word == "swing":
            print(
                "Swing circle AND text verified",
                flush=True
            )
            return .90, (
                rect["left"]+x,
                rect["top"]+y
            )

    return score, position


def force_mouse_release():
    """Release the left button via both PyAutoGUI and Windows input."""
    try:
        pyautogui.mouseUp(button="left")
    finally:
        # MOUSEEVENTF_LEFTUP, independent of PyAutoGUI state.
        user32.mouse_event(0x0004, 0, 0, 0, 0)


def one_swing(hwnd, rect, sct, template):
    guard(hwnd)

    # V21 DESKTOP HEADROOM
    cx = rect["left"] + rect["width"] // 2
    cy = rect["top"] + rect["height"] // 2

    monitor = next(
        (m for m in sct.monitors[1:]
         if m["left"] <= cx < m["left"] + m["width"]
         and m["top"] <= cy < m["top"] + m["height"]),
        None
    )

    if monitor is None:
        print("Display for the target application window not found. No swing.")
        return

    desktop_floor = monitor["top"]
    new_top = (
        desktop_floor + monitor["height"]
        - rect["height"] - 35
    )

    if new_top > rect["top"] + 65:
        move = user32.SetWindowPos
        move.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_uint
        ]
        move.restype = ctypes.c_bool

        success = move(
            ctypes.c_void_p(hwnd), None,
            rect["left"], int(new_top),
            0, 0, 0x0005
        )

        if not success:
            print("Could not reposition the target application. No swing.")
            return

        time.sleep(.35)
        guard(hwnd)
        rect = get_rect(hwnd)

        if rect is None:
            print("Window position unavailable. No swing.")
            return

        print("Moved the target application window lower for full-power backswing.")

    # V26: Resize is optional. V25 stopped on its second run because
    # the window was already 1024 x 576, the minimum size used here.
    # Keep the current window and proceed if there is no safe resize.
    goal_w = max(1024, int(rect["width"] * .80))
    goal_h = max(576, int(rect["height"] * .80))

    can_resize = (
        goal_w < rect["width"]
        and goal_h < rect["height"]
        and goal_w <= monitor["width"] - 20
        and goal_h <= monitor["height"] - 30
    )

    if can_resize:
        x = monitor["left"] + (monitor["width"] - goal_w) // 2
        y = monitor["top"] + monitor["height"] - goal_h - 24

        move = user32.SetWindowPos
        move.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_uint
        ]
        move.restype = ctypes.c_bool

        success = move(
            ctypes.c_void_p(hwnd), None,
            int(x), int(y), int(goal_w), int(goal_h), 0x0014
        )
        if success:
            time.sleep(.35)
            guard(hwnd)
            measured = get_rect(hwnd)
            if (measured is not None
                    and abs(measured["width"] - goal_w) <= 16
                    and abs(measured["height"] - goal_h) <= 16):
                rect = measured
                print("Window resized to", goal_w, "x", goal_h)
            else:
                rect = get_rect(hwnd) or rect
                print("Resize not confirmed; using the current target application window.")
        else:
            print("Resize unavailable; using the current target application window.")
    else:
        print("Window already small enough; using current size:",
              rect["width"], "x", rect["height"])

    # Refresh monitor for the window's final position.
    cx = rect["left"] + rect["width"] // 2
    cy = rect["top"] + rect["height"] // 2
    monitor = next(
        (m for m in sct.monitors[1:]
         if m["left"] <= cx < m["left"] + m["width"]
         and m["top"] <= cy < m["top"] + m["height"]),
        None
    )
    if monitor is None:
        print("Display for the target application window not found after positioning. No swing.")
        return

    frame = capture(sct, rect)

    if not verify_player(frame):
        print(
            "Tigerwould52 not verified. No click."
        )
        return

    detections = []

    for _ in range(3):
        guard(hwnd)

        frame = capture(sct, rect)

        detections.append(
            swing_button(
                frame,
                template,
                rect
            )
        )

        time.sleep(.10)

    score, position = detections[-1]

    if (
        position is None
        or min(
            result[0]
            for result in detections
        ) < MIN_SWING_SCORE
    ):
        print(
            "Swing button not confirmed:",
            round(score, 3)
        )
        return

    # V24: Target application on Monitor 1 (LEFT), Monitor 2 (RIGHT).
    # An upper monitor is NOT required. Keep the entire drag
    # inside the physical display containing the target application window.
    desktop_floor = monitor["top"]
    travel_limit = desktop_floor + 18
    available = position[1] - travel_limit
    print("Using the target application display for mouse travel (side-by-side monitors).")
    print(f"Available upward mouse travel: {max(0, available)}px")

    if available < 45:
        print("Swing button too close to top edge. No swing attempted.")
        return

    meter = meter_rect(rect)

    target = calibrated_target(
        rect,
        meter
    )

    print()
    print("PLAYER VERIFIED:", PLAYER)
    print("Swing confidence:", round(score, 3))
    print("Saved accuracy mark:", target)
    print()


    # Attempt full power, but RELEASE at the display edge and finish the shot.
    pyautogui.moveTo(*position, duration=.10)
    reached = False
    confirmed = 0
    best = 0.0
    started = time.perf_counter()
    stuck = 0

    try:
        guard(hwnd)
        pyautogui.mouseDown(button="left")
        for _ in range(220):
            guard(hwnd)
            if time.perf_counter() - started >= 3.0:
                break

            remaining = pyautogui.position().y - travel_limit
            if remaining >= 2:
                pyautogui.moveRel(0, -min(9, remaining), duration=.012)
                stuck = 0
            else:
                stuck += 1

            reading = estimate_yellow_power(capture(sct, meter))
            if reading is not None:
                best = max(best, reading)
                confirmed = confirmed + 1 if reading >= POWER_TARGET else 0
                if confirmed >= 2:
                    reached = True
                    break

            if stuck >= 2:
                print("Top of display reached; finishing shot.", flush=True)
                break
            time.sleep(.006)
    finally:
        force_mouse_release()
        print("LEFT BUTTON UP SENT (twice)", flush=True)

    print("Highest measured power: {:.0%}".format(best), flush=True)
    if not reached:
        print("Requested shot power not verified; continuing to accuracy shot.", flush=True)

    guard(hwnd)
    click_x = meter["left"] + target
    click_y = meter["top"] + meter["height"] // 2
    pyautogui.moveTo(click_x, click_y, duration=.035)

    print("Backswing completed.")
    print("Watching green bar grow RIGHT...")

    start = time.perf_counter()

    history = deque(maxlen=5)

    records = []
    last_recorded = -1.0

    valid_progress = 0
    clicked = False

    while (
        time.perf_counter() - start
        < RETURN_TIMEOUT
    ):
        guard(hwnd)

        now = time.perf_counter()

        image = capture(
            sct,
            meter
        )

        edge = green_edge(
            image,
            rect,
            meter
        )

        elapsed = now - start

        if elapsed - last_recorded >= .10:
            records.append(
                (
                    elapsed,
                    image.copy(),
                    edge
                )
            )

            last_recorded = elapsed

        if edge is not None:
            history.append(
                (now, edge)
            )

            if len(history) >= 3:
                recent = list(history)[-3:]

                movement = (
                    recent[-1][1]
                    - recent[0][1]
                )

                # The returning green edge
                # must be moving RIGHT.

                if movement >= max(
                    4,
                    int(rect["width"] * .003)
                ):
                    valid_progress += 1
                else:
                    valid_progress = max(
                        0,
                        valid_progress - 1
                    )

                if valid_progress >= 3:
                    elapsed_frames = max(
                        .001,
                        recent[-1][0]
                        - recent[0][0]
                    )

                    speed = max(
                        0,
                        movement / elapsed_frames
                    )

                    # Small lead for input latency.
                    lead = max(
                        6,
                        min(
                            24,
                            int(speed * .020)
                        )
                    )

                    if (
                        target - lead
                        <= edge
                        <= target + 5
                    ):
                        guard(hwnd)

                        # The target application accepts a screen click
                        # during the return phase.
                        # Do not waste time moving
                        # the pointer again.

                        force_mouse_release()
                        pyautogui.click(x=click_x, y=click_y)

                        clicked = True

                        print()
                        print("ACCURACY CLICK PERFORMED")
                        print("Green edge:", edge)
                        print("Mark:", target)
                        print("Lead:", lead)

                        break

        time.sleep(.007)

    save_trace(
        records,
        target
    )

    print()

    if not clicked:
        # Explicit best-effort fallback requested: never abandon the shot.
        # This may miss the accuracy zone if the return HUD was unreadable.
        guard(hwnd)
        force_mouse_release()
        pyautogui.click(x=click_x, y=click_y)
        clicked = True
        print("FALLBACK ACCURACY CLICK SENT (meter not tracked).", flush=True)

    if clicked:
        print(
            "ONE SWING ATTEMPTED."
        )
        print(
            "Check whether the ball traveled."
        )

    else:
        print(
            "Green return was not verified "
            "at the accuracy mark."
        )
        print(
            "No guessed accuracy click."
        )

    print(
        r"Trace: automation_debug\green_return_trace.png"
    )


# ==================================================
# MAIN
# ==================================================

def main():
    setup()

    try:
        pytesseract.get_tesseract_version()
    except Exception:
        print("Tesseract OCR unavailable.")
        return

    template = cv2.imread(
        str(TEMPLATE),
        cv2.IMREAD_GRAYSCALE
    )

    if template is None:
        print("Missing swing_button.png")
        return

    print("=" * 52)
    print("AUTOMATION CONTROLLER - TIGERWOULD52")
    print("AUTOMATIC SHOT CONTROLLER V26")
    print("=" * 52)

    print("Game launching: DISABLED")
    print("Game mode:", GAME_MODE)
    print("Maximum swing attempts: ONE")
    print()
    print("F8 = One automatic swing")
    print("F9 = Emergency stop")
    print("CTRL+C = Stop from terminal")
    print()

    previous_f8 = False

    try:
        factory = getattr(
            mss,
            "MSS",
            mss.mss
        )

        with factory() as sct:
            while True:
                if pressed(VK_F9):
                    print("Stopped by F9.")
                    return

                hwnd = find_wgt()

                focused = (
                    hwnd is not None
                    and user32.GetForegroundWindow()
                    == hwnd
                )

                f8 = pressed(VK_F8)

                if (
                    focused
                    and f8
                    and not previous_f8
                ):
                    rect = get_rect(hwnd)

                    if rect is not None:
                        one_swing(
                            hwnd,
                            rect,
                            sct,
                            template
                        )

                    # Stop after one attempt.
                    return

                previous_f8 = (
                    f8 if focused else False
                )

                time.sleep(.05)

    except (
        KeyboardInterrupt,
        pyautogui.FailSafeException
    ):
        print("Emergency stop.")

    except Exception as error:
        print(
            "Stopped safely:",
            error
        )

    finally:
        force_mouse_release()
        print("AUTOMATION CONTROLLER CLOSED")




# ============================================================
# V32: ONE-RUN SHOT READER, AIM + AUTOMATIC SWING
# Designed for the illustrated short 12-yard, 6-inch-uphill chip.
# Requires existing swing_button.png, automation_accuracy.json, and
# Tesseract in the same setup as V26. No keyboard shortcuts needed.
# ============================================================

import math

DEBUG.mkdir(exist_ok=True)

# User's example: PW shows 16 yards, 12 yards to pin, 6 inches up.
# These are explicit fallback inputs ONLY for this exact shot.
PRESET_YARDS = 12
PRESET_UP_IN = 6
PRESET_CLUB_YARDS = 16
PRESET_WIND_LEFT_MPH = 11
COUNTDOWN = 8


def _ocr_region(frame, bounds, psm=6):
    h, w = frame.shape[:2]
    x0,y0,x1,y1 = bounds
    patch = frame[int(h*y0):int(h*y1), int(w*x0):int(w*x1)]
    if patch.size == 0:
        return ''
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, None, fx=4, fy=4,
                      interpolation=cv2.INTER_CUBIC)
    gray = cv2.GaussianBlur(gray, (3,3), 0)
    readings = []
    for im in (gray, cv2.threshold(gray,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)[1]):
        try:
            readings.append(pytesseract.image_to_string(im, config=f'--psm {psm}'))
        except Exception:
            pass
    return '\n'.join(readings)


def read_shot(frame):
    # The floating distance sign is in the upper middle of the application view.
    text = _ocr_region(frame, (.38,.17,.65,.48), 11)
    text = text.upper().replace('|','1').replace('O','0')
    y = re.search(r'(\d{1,3})\s*(?:YDS?|YD5)', text)
    # OCR may return the large digits and unit on separate lines.
    if not y:
        y = re.search(r'(?:^|\n)\s*(\d{1,3})\s*(?:\n|\s+).*?YDS?', text, re.S)
    z = re.search(r'(\d{1,2})\s*(?:IN|1N)', text)
    yards = int(y.group(1)) if y else None
    up = int(z.group(1)) if z else None
    return yards, up, text


def find_flagpole(frame):
    # Search vertical bright strokes beneath the central target sign.
    h,w = frame.shape[:2]
    x0,x1 = int(.34*w),int(.68*w)
    y0,y1 = int(.31*h),int(.70*h)
    crop = frame[y0:y1,x0:x1]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (0,0,145), (179,95,255))
    lines = cv2.HoughLinesP(mask, 1, np.pi/180, threshold=19,
                            minLineLength=max(21,int(.045*h)), maxLineGap=10)
    candidates=[]
    if lines is not None:
        # OpenCV may return (N,1,4), (N,4), or a single 4-element line.
        # Normalize to rows of four coordinates before iterating.
        segments = np.asarray(lines).reshape(-1, 4)
        for ax, ay, bx, by in segments:
            ax, ay, bx, by = int(ax), int(ay), int(bx), int(by)
            dx=abs(bx-ax); dy=abs(by-ay)
            cx=(ax+bx)/2+x0; cy=(ay+by)/2+y0
            if dy >= 22 and dx <= max(5,dy*.12):
                # Favor center field and taller poles.
                score = dy-abs(cx-w*.5)*.55
                candidates.append((score,int(cx),int(cy)))
    if not candidates:
        return None
    _,x,y=max(candidates)
    return x,y


def check_key_stop():
    if pressed(VK_F9):
        raise KeyboardInterrupt('F9 stop')


def v32_main():
    global POWER_TARGET
    setup()
    print('AUTOMATION V33 - READ 12 YARDS / 6 IN UP, AIM, THEN SWING')
    print('Monitor 1: target application | Monitor 2: PowerShell')
    print('F9: emergency stop | Ctrl+C: terminal stop')
    print('One shot only. Existing game must be at address before running.')
    template=cv2.imread(str(TEMPLATE),cv2.IMREAD_GRAYSCALE)
    if template is None:
        print('Missing swing_button.png in the local test workspace');return
    if not CALIBRATION.exists():
        print('Missing automation_accuracy.json in the local test workspace');return
    input('Press Enter for countdown; then click WGT once and HANDS OFF... ')
    for n in range(COUNTDOWN,0,-1):
        check_key_stop();print(f'{n}...',flush=True);time.sleep(1)
    hwnd=find_wgt()
    if hwnd is None:
        print('Target application window not found. No shot.');return
    guard(hwnd)
    with mss.mss() as sct:
        rect=get_rect(hwnd)
        if rect is None:
            print('Target application window bounds unavailable');return
        before=capture(sct,rect)
        cv2.imwrite(str(DEBUG/'v33_before.png'),before)
        if not verify_player(before):
            print('Player not verified; no shot.');return
        original_score,original_pos=swing_button(before,template,rect)
        if original_pos is None or original_score < MIN_SWING_SCORE:
            print(f'Swing button not visible BEFORE aiming ({original_score:.3f}).');return
        y,up,raw=read_shot(before)
        print('OCR text:',repr(raw[:120]))
        if y is None:
            y=PRESET_YARDS
            print('OCR could not confirm yardage. USING EXAMPLE PRESET: 12 yd.')
        if up is None:
            up=PRESET_UP_IN
            print('OCR could not confirm elevation. USING EXAMPLE PRESET: +6 in.')
        print(f'TARGET: {y} yards, +{up} inches uphill')
        if not (9 <= y <= 16 and 0 <= up <= 12):
            print('Shot differs from calibrated 12-yard chip. No automatic guessed shot.');return
        # Approximate uphill adjustment: 1 extra yard for each 36 in of rise.
        effective_yards=y+up/36.0
        # This short-chip power estimate accounts for a nonlinear swing curve.
        # Do not claim this achieves exact carry.
        POWER_TARGET=min(.95,max(.45,effective_yards/PRESET_CLUB_YARDS))
        print(f'PW short-chip starting power: {POWER_TARGET:.0%} (estimate)')
        flag=find_flagpole(before)
        if flag is None:
            print('Flagpole not recognized reliably; no blind aim/shot.');return
        print(f'Flagpole detected near window-relative ({flag[0]-rect["left"] if False else flag[0]}, {flag[1]})')
        # 80px right produced a one-yard reduction in the previous manual test.
        # It is a small TEST correction for the visible leftward wind;
        # not a trajectory-validated wind formula.
        drag=80 if y<=16 else 0
        start=(rect['left']+flag[0],rect['top']+flag[1])
        end=(start[0]+drag,start[1])
        if end[0]>=rect['left']+rect['width']-30:
            print('Not enough room to safely drag aim.');return
        print(f'AIM: move flag {drag}px right (calibration, not precise physics)')
        try:
            guard(hwnd)
            pyautogui.moveTo(*start,duration=.12)
            pyautogui.mouseDown(button='left')
            for i in range(1,9):
                guard(hwnd)
                pyautogui.moveTo(start[0]+round(drag*i/8),start[1],duration=.12)
        finally:
            force_mouse_release()
        time.sleep(.9)
        guard(hwnd)
        rect2=get_rect(hwnd)
        if rect2 is None:
            return
        after=capture(sct,rect2)
        cv2.imwrite(str(DEBUG/'v33_after_aim.png'),after)
        ay,aup,_=read_shot(after)
        print('AFTER AIM OCR:',ay if ay is not None else 'unreadable')
        # The swing button often disappears temporarily while the aim overlay
        # is active. Do not trigger a blind drag on scenery.
        pyautogui.moveTo(rect2['left']+int(.7*rect2['width']),
                           rect2['top']+int(.86*rect2['height']),duration=.1)
        time.sleep(.5)
        score=0
        for i in range(12):
            guard(hwnd)
            rect2=get_rect(hwnd)
            shot_frame=capture(sct,rect2)
            score,pos=swing_button(shot_frame,template,rect2)
            if pos is not None and score>=MIN_SWING_SCORE:
                break
            time.sleep(.2)
        else:
            cv2.imwrite(str(DEBUG/'v33_swing_not_visible.png'),shot_frame)
            print(f'SWING NOT STARTED: after-aim button unreadable ({score:.3f}).')
            print('Check automation_debug\v33_swing_not_visible.png');return
        print(f'Swing confirmed: {score:.3f}. AUTOSWING NOW.',flush=True)
        one_swing(hwnd,rect2,sct,template)
        print('Attempt complete. Check whether the ball moved in the target application.',flush=True)


if __name__ == '__main__':
    try:
        v32_main()
    except (KeyboardInterrupt,pyautogui.FailSafeException):
        print('Stopped by emergency release.')
    except Exception as e:
        import traceback
        print('Stopped safely:',e)
        traceback.print_exc()
    finally:
        force_mouse_release()
        print('V33 CONTROLLER CLOSED')
