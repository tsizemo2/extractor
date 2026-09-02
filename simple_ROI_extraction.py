#!/usr/bin/env python3
"""
simple_ROI_extraction.py -- Split a 2x2 multi-cage recording into one video per cage.

For each recording in a folder, the user draws a box around each of the four
cages on a reference frame. The script then writes four cropped videos, encoded
for DeepLabCut, plus a JSON record of the exact pixel coordinates used.

The camera is not in the same position across recordings, so ROIs are drawn
per recording. That is the point of the tool.

Usage
-----
    python simple_ROI_extraction.py                 # opens a folder picker
    python simple_ROI_extraction.py "D:\\path\\to\\videos"

Requires: opencv-python, and ffmpeg (see find_ffmpeg() for how it is located).

Osman Lab. See README.md for install and troubleshooting.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

try:
    import cv2
except ImportError:
    sys.exit(
        "OpenCV is not installed.\n"
        "Fix it with:   pip install opencv-python\n"
    )

import numpy as np

__version__ = "1.2.0"

# ---------------------------------------------------------------------------
# Settings -- adjust these if the lab's needs change
# ---------------------------------------------------------------------------

# Cage labels, in the order the user is asked to draw them.
# These strings become the output filename suffixes.
CAGE_LABELS = ["topLeft", "topRight", "bottomLeft", "bottomRight"]

# Friendly names shown on screen while drawing.
CAGE_PROMPTS = {
    "topLeft": "TOP-LEFT CAGE",
    "topRight": "TOP-RIGHT CAGE",
    "bottomLeft": "BOTTOM-LEFT CAGE",
    "bottomRight": "BOTTOM-RIGHT CAGE",
}

# Encoding. CRF 17 is visually lossless for behavior footage; lower = bigger and
# better, higher = smaller and worse. yuv420p and even dimensions are what make
# the output readable by DeepLabCut and every standard player.
CRF = 17
PRESET = "medium"
PIX_FMT = "yuv420p"

# Output framing.
#   True  -> every output is the SAME size as the source (e.g. 1920x1080), with
#            the cage sitting at its original position and solid black
#            everywhere else. All four cages therefore share one geometry, and
#            a coordinate in an output is the same coordinate in the source --
#            pose data maps straight back with no offset arithmetic.
#   False -> tight crops, each only as big as its own cage. Much smaller frames
#            to process, but the four differ in size and their coordinates are
#            offset from the source.
# The --tight command-line flag overrides this to False for one run.
PAD_TO_SOURCE_SIZE = True

# The reference image is a per-pixel median over this many evenly spaced frames.
# It shows the cages with everything that moves (hands, template boards, animals)
# averaged away. More samples = cleaner but slower; 15 takes a few seconds.
MEDIAN_SAMPLES = 15

# If the user asks for a real frame instead, start this far into the clip.
REFERENCE_FRAME_POSITION = 0.10

# Display enhancement for red / infrared lit recordings. Display only -- this
# never touches the video that gets written.
CLAHE_CLIP = 2.0
CLAHE_TILES = (12, 12)

# Input formats to look for.
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".mpg", ".mpeg", ".wmv"}

# Subfolder (inside the input folder) that receives the output.
OUTPUT_SUBFOLDER = "cropped"

# Largest on-screen size for the drawing window. Reduced automatically to fit
# the actual screen when the screen size can be determined.
MAX_DISPLAY_W = 1600
MAX_DISPLAY_H = 900

# Minimum accepted box size, in source pixels. Guards against stray clicks.
MIN_ROI_PIXELS = 20

WINDOW = "simple_ROI_extraction"

# Distinct colors per cage (BGR).
CAGE_COLORS = [
    (80, 200, 255),   # amber
    (120, 255, 130),  # green
    (255, 170, 90),   # blue
    (190, 130, 255),  # pink
]


# ---------------------------------------------------------------------------
# ffmpeg discovery
# ---------------------------------------------------------------------------

def find_ffmpeg() -> tuple[str, str]:
    """Locate ffmpeg and ffprobe.

    Checks PATH, then the usual Windows install locations, then falls back to
    the binary shipped with the imageio-ffmpeg pip package. Returns
    (ffmpeg_path, ffprobe_path); ffprobe may be "" if only imageio's ffmpeg
    was found, in which case frame verification is skipped.
    """
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    if ffmpeg:
        return ffmpeg, (ffprobe or "")

    if platform.system() == "Windows":
        candidates = [
            Path(r"C:\ffmpeg\bin"),
            Path(r"C:\Program Files\ffmpeg\bin"),
            Path(r"C:\ProgramData\chocolatey\bin"),
            Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "WinGet" / "Links",
        ]
        for folder in candidates:
            exe = folder / "ffmpeg.exe"
            if exe.is_file():
                probe = folder / "ffprobe.exe"
                return str(exe), (str(probe) if probe.is_file() else "")

    # Last resort: pip install imageio-ffmpeg bundles a working binary.
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe(), ""
    except Exception:
        pass

    sys.exit(
        "Could not find ffmpeg.\n\n"
        "Easiest fix, works without admin rights:\n"
        "    pip install imageio-ffmpeg\n\n"
        "Then run this script again."
    )


def ffmpeg_supports_fps_mode(ffmpeg: str) -> bool:
    """ffmpeg >= 5.1 spells frame passthrough '-fps_mode'; older uses '-vsync'."""
    try:
        out = subprocess.run(
            [ffmpeg, "-version"], capture_output=True, text=True, timeout=20
        ).stdout
        m = re.search(r"ffmpeg version n?(\d+)\.(\d+)", out)
        if not m:
            return False
        major, minor = int(m.group(1)), int(m.group(2))
        return (major, minor) >= (5, 1)
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Folder / file handling
# ---------------------------------------------------------------------------

def pick_folder() -> Path:
    """Open a folder picker, falling back to a typed path if there is no GUI."""
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        chosen = filedialog.askdirectory(title="Select the folder containing your recordings")
        root.destroy()
        if chosen:
            return Path(chosen)
        sys.exit("No folder selected. Nothing to do.")
    except Exception:
        typed = input("Paste the full path to the folder of recordings: ").strip().strip('"')
        if not typed:
            sys.exit("No folder given. Nothing to do.")
        return Path(typed)


def screen_size() -> tuple[int, int]:
    try:
        import tkinter as tk

        root = tk.Tk()
        root.withdraw()
        w, h = root.winfo_screenwidth(), root.winfo_screenheight()
        root.destroy()
        # Leave room for the taskbar and window chrome.
        return int(w * 0.92), int(h * 0.88)
    except Exception:
        return MAX_DISPLAY_W, MAX_DISPLAY_H


def list_videos(folder: Path) -> list[Path]:
    files = [
        p for p in sorted(folder.iterdir())
        if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS and not p.name.startswith(".")
    ]
    return files


# ---------------------------------------------------------------------------
# Frame grabbing
# ---------------------------------------------------------------------------

def probe_video(path: Path):
    """Return (width, height, total_frames, fps) without decoding the whole file."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open {path.name}")
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    cap.release()
    if w <= 0 or h <= 0:
        raise RuntimeError(f"Could not read video dimensions from {path.name}")
    return w, h, total, fps


def variable_frame_rate(ffprobe: str, path: Path):
    """Detect a variable-rate source.

    A VFR recording still crops correctly and keeps frame-for-frame alignment,
    but frame index no longer maps to a constant time step -- which matters for
    anything computed from pose data in units of time. Worth saying out loud.
    """
    if not ffprobe:
        return None
    try:
        out = subprocess.run(
            [ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries",
             "stream=r_frame_rate,avg_frame_rate", "-of", "csv=p=0", str(path)],
            capture_output=True, text=True, timeout=60,
        ).stdout.strip()
        parts = [p for p in out.replace("\n", ",").split(",") if "/" in p]
        if len(parts) < 2:
            return None

        def to_f(frac):
            a, b = frac.split("/")
            return float(a) / float(b) if float(b) else 0.0

        nominal, average = to_f(parts[0]), to_f(parts[1])
        if not nominal or not average:
            return None
        if abs(nominal - average) / nominal > 0.01:
            return (nominal, average)
    except Exception:
        pass
    return None


# ---------------------------------------------------------------------------
# ROI drawing
# ---------------------------------------------------------------------------

BANNER_H = 62


def fitted_scale(text, width, base, thickness, floor=0.30):
    """Largest font scale at or below `base` that keeps `text` inside `width`.

    A zoomed view can be much narrower than the screen, and an instruction line
    that runs off the edge hides the very keys it is documenting.
    """
    scale = base
    while scale > floor:
        (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
        if tw <= width:
            return scale
        scale -= 0.02
    return floor


def banner(image: np.ndarray, line1: str, line2: str) -> np.ndarray:
    """Add a dark instruction strip across the top of an image."""
    h, w = image.shape[:2]
    out = np.zeros((h + BANNER_H, w, 3), dtype=image.dtype)
    out[BANNER_H:] = image
    out[:BANNER_H] = (30, 30, 30)
    avail = w - 28
    cv2.putText(out, line1, (14, 26), cv2.FONT_HERSHEY_SIMPLEX,
                fitted_scale(line1, avail, 0.68, 2), (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(out, line2, (14, 50), cv2.FONT_HERSHEY_SIMPLEX,
                fitted_scale(line2, avail, 0.46, 1), (185, 185, 185), 1, cv2.LINE_AA)
    return out


def enhance_for_display(image: np.ndarray) -> np.ndarray:
    """Make cage walls visible under red / infrared lighting.

    These recordings carry almost all their signal in the red channel, which is
    partly saturated -- the raw view is a near-uniform red field in which the
    acrylic walls are nearly invisible. Converting to grey (which weights red at
    0.299, taming the saturation) and then applying CLAHE brings the walls out.

    NOTE: this is for display purposes only. The video that gets written is never touched by this.
    """
    grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    grey = cv2.createCLAHE(clipLimit=CLAHE_CLIP,
                           tileGridSize=CLAHE_TILES).apply(grey)
    return cv2.cvtColor(grey, cv2.COLOR_GRAY2BGR)


class View:
    """A rectangular region of the source frame, shown at some zoom level.

    Boxes are drawn in display coordinates; this converts them back to true
    source pixels. Zooming in is what makes precise drawing possible when the
    cage array occupies only a fraction of the frame.
    """

    def __init__(self, ox, oy, vw, vh, scale):
        self.ox, self.oy, self.vw, self.vh, self.scale = ox, oy, vw, vh, scale

    @classmethod
    def fit(cls, region, disp_max):
        ox, oy, vw, vh = region
        scale = min(disp_max[0] / vw, (disp_max[1] - BANNER_H) / vh)
        return cls(ox, oy, vw, vh, scale)

    def render(self, base, enhanced):
        crop = base[self.oy:self.oy + self.vh, self.ox:self.ox + self.vw]
        if enhanced:
            crop = enhance_for_display(crop)
        return cv2.resize(crop, (max(int(self.vw * self.scale), 1),
                                 max(int(self.vh * self.scale), 1)),
                          interpolation=cv2.INTER_AREA)

    def to_source(self, bx, by, bw, bh):
        return (self.ox + bx / self.scale, self.oy + by / self.scale,
                bw / self.scale, bh / self.scale)


def reference_image(path: Path, total: int, log_fn=print):
    """A clean, empty view of the cages, built as a per-pixel median over the
    recording.

    Any single frame may have a hand, a template board or an animal sitting on
    a cage boundary. Across evenly spaced frames those things move, so the
    median of them is the part of the scene that does not move: the cages.
    """
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open {path.name}")

    if total and total > MEDIAN_SAMPLES:
        indices = np.linspace(0, total - 1, MEDIAN_SAMPLES).astype(int)
    else:
        indices = None

    frames = []
    if indices is not None:
        for i in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
            ok, f = cap.read()
            if ok and f is not None:
                frames.append(f)
    if not frames:
        # Seeking failed, or the clip is very short: fall back to the first
        # frames we can read straight through.
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        for _ in range(MEDIAN_SAMPLES):
            ok, f = cap.read()
            if not ok:
                break
            frames.append(f)
    cap.release()

    if not frames:
        raise RuntimeError(f"Could not read any frame from {path.name}")
    if len(frames) == 1:
        return frames[0], 1
    return np.median(np.stack(frames), axis=0).astype(np.uint8), len(frames)


def single_frame(path: Path, index: int):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return None
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, index))
    ok, f = cap.read()
    cap.release()
    return f if ok else None


class RoiDrawer:
    """Interactive box drawing over a View of a base image."""

    def __init__(self, base, view, labels, prompts):
        self.view = view
        self.labels = labels
        self.prompts = prompts
        self.enhanced = False
        self.boxes: list[tuple[int, int, int, int]] = []
        self.dragging = False
        self.start = (0, 0)
        self.current = (0, 0)
        self.note = ""
        self.set_base(base)

    def set_base(self, base):
        self.base = base
        self._refresh()

    def set_view(self, view):
        self.view = view
        self._refresh()

    def toggle_enhanced(self):
        self.enhanced = not self.enhanced
        self._refresh()

    def _refresh(self):
        self.display = self.view.render(self.base, self.enhanced)

    # -- mouse -------------------------------------------------------------
    def on_mouse(self, event, x, y, flags, param):
        if len(self.boxes) >= len(self.labels):
            return
        if event == cv2.EVENT_LBUTTONDOWN:
            self.dragging = True
            self.start = (x, y)
            self.current = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and self.dragging:
            self.current = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and self.dragging:
            self.dragging = False
            self.current = (x, y)
            x0, y0 = self.start
            x1, y1 = self.current
            bx, by = min(x0, x1), min(y0, y1)
            bw, bh = abs(x1 - x0), abs(y1 - y0)
            # Ignore stray clicks: judge the size in SOURCE pixels.
            if (bw / self.view.scale >= MIN_ROI_PIXELS
                    and bh / self.view.scale >= MIN_ROI_PIXELS):
                self.boxes.append((bx, by, bw, bh))

    # -- rendering ---------------------------------------------------------
    def render(self, line1, line2):
        canvas = self.display.copy()

        for i, (x, y, w, h) in enumerate(self.boxes):
            color = CAGE_COLORS[i % len(CAGE_COLORS)]
            cv2.rectangle(canvas, (x, y), (x + w, y + h), color, 2)
            label_chip(canvas, x, y, self.labels[i], color, scale=0.6, above=True)

        if self.dragging:
            x0, y0 = self.start
            x1, y1 = self.current
            color = CAGE_COLORS[len(self.boxes) % len(CAGE_COLORS)]
            cv2.rectangle(canvas, (x0, y0), (x1, y1), color, 2)
            # Crosshair guides -- helps line an edge up with a distant wall.
            cv2.line(canvas, (x1, 0), (x1, canvas.shape[0]), color, 1)
            cv2.line(canvas, (0, y1), (canvas.shape[1], y1), color, 1)

        return banner(canvas, line1, line2)

    def next_label(self):
        if len(self.boxes) < len(self.labels):
            return self.labels[len(self.boxes)]
        return None


def label_chip(image, x, y, text, color, scale=0.7, above=False):
    """Filled label with dark text -- stays readable over any cage color.

    With above=True the chip sits just outside the box's top edge rather than on
    top of it. The top wall is one of the things the user is checking, so
    covering it with a label defeats the point of the check screen.
    """
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    chip_h = th + 12
    if above and y - chip_h - 2 >= 0:
        y = y - chip_h - 2
    x = max(0, min(x, image.shape[1] - tw - 15))
    y = max(0, min(y, image.shape[0] - chip_h - 1))
    cv2.rectangle(image, (x, y), (x + tw + 14, y + chip_h), color, -1)
    cv2.putText(image, text, (x + 7, y + th + 5), cv2.FONT_HERSHEY_SIMPLEX,
                scale, (20, 20, 20), 2, cv2.LINE_AA)


def finalise_rois(boxes, view, labels, src_w, src_h) -> list[dict]:
    """Convert display-space boxes to clamped, even-sized source-pixel ROIs.

    H.264 with yuv420p requires even width and height. Odd dimensions are a
    classic silent ffmpeg failure, so they are forced even here.
    """
    rois = []
    for label, box in zip(labels, boxes):
        fx, fy, fw, fh = view.to_source(*box)
        x, y, w, h = int(round(fx)), int(round(fy)), int(round(fw)), int(round(fh))

        x = max(0, min(x, src_w - 2))
        y = max(0, min(y, src_h - 2))
        w = min(w, src_w - x)
        h = min(h, src_h - y)

        w -= w % 2
        h -= h % 2
        x -= x % 2
        y -= y % 2

        rois.append({"cage": label, "x": x, "y": y, "width": w, "height": h})
    return rois


def build_confirm_image(frame, rois, max_w, max_h, enhanced=False) -> np.ndarray:
    """The cage region with the boxes drawn, beside a 2x2 montage of the crops."""
    # Zoom the annotated view to the drawn area plus a margin, so the check is
    # made at a useful size rather than on a thumbnail of the whole room.
    xs = [r["x"] for r in rois] + [r["x"] + r["width"] for r in rois]
    ys = [r["y"] for r in rois] + [r["y"] + r["height"] for r in rois]
    pad_x = max(int((max(xs) - min(xs)) * 0.06), 12)
    pad_y = max(int((max(ys) - min(ys)) * 0.06), 12)
    ax0 = max(0, min(xs) - pad_x)
    ay0 = max(0, min(ys) - pad_y)
    ax1 = min(frame.shape[1], max(xs) + pad_x)
    ay1 = min(frame.shape[0], max(ys) + pad_y)

    annotated = frame[ay0:ay1, ax0:ax1].copy()
    if enhanced:
        annotated = enhance_for_display(annotated)
    for i, r in enumerate(rois):
        color = CAGE_COLORS[i % len(CAGE_COLORS)]
        cv2.rectangle(annotated, (r["x"] - ax0, r["y"] - ay0),
                      (r["x"] - ax0 + r["width"], r["y"] - ay0 + r["height"]),
                      color, 2)
        label_chip(annotated, r["x"] - ax0, r["y"] - ay0, r["cage"], color,
                   scale=0.6, above=True)

    # Montage of the actual crops. Tiles letterbox rather than stretch, so a
    # mis-drawn box looks wrong here instead of being normalized into looking fine.
    # Shape the tiles like the cages themselves, so crops fill them instead of
    # sitting in thick letterbox bands.
    mean_aspect = float(np.mean([r["width"] / max(r["height"], 1) for r in rois]))
    mean_aspect = min(max(mean_aspect, 0.5), 2.0)
    tile_h = 300
    tile_w = int(tile_h * mean_aspect)
    tiles = []
    for i, r in enumerate(rois):
        crop = frame[r["y"]:r["y"] + r["height"], r["x"]:r["x"] + r["width"]]
        tile = np.full((tile_h, tile_w, 3), 45, dtype=np.uint8)
        if crop.size:
            if enhanced:
                crop = enhance_for_display(crop)
            ch, cw = crop.shape[:2]
            f = min((tile_w - 8) / cw, (tile_h - 8) / ch)
            resized = cv2.resize(crop, (max(int(cw * f), 1), max(int(ch * f), 1)),
                                 interpolation=cv2.INTER_AREA)
            rh, rw = resized.shape[:2]
            oy, ox = (tile_h - rh) // 2, (tile_w - rw) // 2
            tile[oy:oy + rh, ox:ox + rw] = resized
        color = CAGE_COLORS[i % len(CAGE_COLORS)]
        cv2.rectangle(tile, (0, 0), (tile_w - 1, tile_h - 1), color, 3)
        label_chip(tile, 3, 3, r["cage"], color, scale=0.6)
        tiles.append(tile)

    montage = np.vstack([np.hstack(tiles[0:2]), np.hstack(tiles[2:4])])

    ah, aw = annotated.shape[:2]
    mh, mw = montage.shape[:2]
    montage_w = int(mw * ah / mh)
    max_montage_w = max(int(aw * 0.55), 200)
    if montage_w > max_montage_w:
        montage_h = int(mh * max_montage_w / mw)
        montage = cv2.resize(montage, (max_montage_w, montage_h),
                             interpolation=cv2.INTER_AREA)
        pad = np.full((ah, max_montage_w, 3), 30, dtype=np.uint8)
        oy = max(0, (ah - montage_h) // 2)
        pad[oy:oy + montage_h] = montage[:ah - oy]
        montage = pad
    else:
        montage = cv2.resize(montage, (montage_w, ah), interpolation=cv2.INTER_AREA)

    combined = np.hstack([annotated, montage])

    ch, cw = combined.shape[:2]
    fit = min(max_w / cw, (max_h - BANNER_H) / ch)
    if fit != 1.0:
        combined = cv2.resize(combined, None, fx=fit, fy=fit,
                              interpolation=cv2.INTER_AREA if fit < 1 else cv2.INTER_LINEAR)

    return banner(
        combined,
        "Check each panel on the right holds ONE whole cage, with no wall from a neighbour.",
        "[Enter] looks right, start encoding   [R] redraw   [E] enhance   "
        "[Esc] skip this video   [Q] quit",
    )


def open_window():
    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    try:
        cv2.setWindowProperty(WINDOW, cv2.WND_PROP_TOPMOST, 1)
    except Exception:
        pass


def draw_rois_for_video(video_path, base, src_w, src_h, total, disp_max, log_fn=print):
    """Two-stage ROI drawing. Returns (rois | 'skip' | 'quit', info dict).

    Stage 1 frames the cage block so stage 2 can be drawn zoomed in. In these
    recordings the 2x2 array covers well under a fifth of the frame; drawing the
    cages on a fit-to-screen view of the whole room would throw away most of the
    available precision.
    """
    full_view = View.fit((0, 0, src_w, src_h), disp_max)
    info = {"reference": "median composite", "enhanced": False,
            "frame_index": None, "zoomed": False}

    live_index = [None]  # boxed so the nested helpers can write to it

    def swap_source(drawer, want_median, step=0):
        """Switch the reference image between the median composite and a real
        frame, or step to a different real frame."""
        if want_median:
            live_index[0] = None
            drawer.set_base(base)
            drawer.note = "reference: median composite"
            info["reference"] = "median composite"
            return
        if live_index[0] is None:
            live_index[0] = int(total * 0.10) if total else 0
        else:
            jump = max(1, total // 20) if total else 30
            live_index[0] = max(0, min(live_index[0] + step * jump,
                                       (total - 1) if total else 0))
        f = single_frame(video_path, live_index[0])
        if f is not None:
            drawer.set_base(f)
            drawer.note = f"reference: frame {live_index[0]} of {total}"
            info["reference"] = "single frame"
            info["frame_index"] = live_index[0]

    # ---- stage 1: frame the cage block ----------------------------------
    focus_region = (0, 0, src_w, src_h)
    stage1 = RoiDrawer(base, full_view, ["cage block"], {})
    open_window()
    cv2.setMouseCallback(WINDOW, stage1.on_mouse)
    stage1.note = "reference: median composite"

    while True:
        line1 = "Step 1 of 2:  drag a box around the WHOLE 2x2 cage block, a little loose."
        line2 = ("[Enter] use it (or use the whole frame if nothing drawn)   [U] undo   "
                 f"[E] enhance   [M] median / [N][B] other frame   [Esc] skip   [Q] quit"
                 f"   |   {stage1.note}")
        cv2.imshow(WINDOW, stage1.render(line1, line2))
        key = cv2.waitKey(20) & 0xFF

        if key in (13, 10):
            if stage1.boxes:
                fx, fy, fw, fh = full_view.to_source(*stage1.boxes[0])
                pad_x, pad_y = fw * 0.04, fh * 0.04
                x0 = int(max(0, fx - pad_x))
                y0 = int(max(0, fy - pad_y))
                x1 = int(min(src_w, fx + fw + pad_x))
                y1 = int(min(src_h, fy + fh + pad_y))
                focus_region = (x0, y0, max(x1 - x0, 2), max(y1 - y0, 2))
                info["zoomed"] = True
            break
        elif key in (ord("u"), ord("U")) and stage1.boxes:
            stage1.boxes.pop()
        elif key in (ord("e"), ord("E")):
            stage1.toggle_enhanced()
            info["enhanced"] = stage1.enhanced
        elif key in (ord("m"), ord("M")):
            swap_source(stage1, want_median=True)
        elif key in (ord("n"), ord("N")):
            swap_source(stage1, want_median=False, step=1)
        elif key in (ord("b"), ord("B")):
            swap_source(stage1, want_median=False, step=-1)
        elif key == 27:
            cv2.destroyAllWindows()
            return "skip", info
        elif key in (ord("q"), ord("Q")):
            cv2.destroyAllWindows()
            return "quit", info
        elif cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            cv2.destroyAllWindows()
            return "quit", info

    zoom_view = View.fit(focus_region, disp_max)
    carry_enhanced = stage1.enhanced
    carry_base = stage1.base

    # ---- stage 2: the four cages, then confirm --------------------------
    while True:
        drawer = RoiDrawer(carry_base, zoom_view, CAGE_LABELS, CAGE_PROMPTS)
        drawer.enhanced = carry_enhanced
        drawer._refresh()
        drawer.note = ("reference: median composite" if live_index[0] is None
                       else f"reference: frame {live_index[0]} of {total}")
        open_window()
        cv2.setMouseCallback(WINDOW, drawer.on_mouse)

        decision = None
        while decision is None:
            nxt = drawer.next_label()
            zoom_txt = f"{zoom_view.scale:.1f}x" if info["zoomed"] else "fit"
            if nxt:
                line1 = (f"Step 2 of 2:  draw a box around the {CAGE_PROMPTS[nxt]}"
                         f"   ({len(drawer.boxes) + 1} of {len(CAGE_LABELS)})")
            else:
                line1 = "All four cages marked.   [Enter] continue to the check screen"
            line2 = (f"[U] undo   [R] restart   [E] enhance   [M] median / [N][B] other frame   "
                     f"[F] reframe   [Esc] skip   [Q] quit   |   {drawer.note}   |   {zoom_txt}")
            cv2.imshow(WINDOW, drawer.render(line1, line2))
            key = cv2.waitKey(20) & 0xFF

            if key in (13, 10) and len(drawer.boxes) == len(CAGE_LABELS):
                decision = "confirm"
            elif key in (ord("u"), ord("U")) and drawer.boxes:
                drawer.boxes.pop()
            elif key in (ord("r"), ord("R")):
                drawer.boxes.clear()
            elif key in (ord("e"), ord("E")):
                drawer.toggle_enhanced()
                carry_enhanced = drawer.enhanced
                info["enhanced"] = drawer.enhanced
            elif key in (ord("m"), ord("M")):
                swap_source(drawer, want_median=True)
                carry_base = drawer.base
            elif key in (ord("n"), ord("N")):
                swap_source(drawer, want_median=False, step=1)
                carry_base = drawer.base
            elif key in (ord("b"), ord("B")):
                swap_source(drawer, want_median=False, step=-1)
                carry_base = drawer.base
            elif key in (ord("f"), ord("F")):
                cv2.destroyAllWindows()
                return draw_rois_for_video(video_path, base, src_w, src_h,
                                           total, disp_max, log_fn)
            elif key == 27:
                decision = "skip"
            elif key in (ord("q"), ord("Q")):
                decision = "quit"
            elif cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                decision = "quit"

        if decision in ("skip", "quit"):
            cv2.destroyAllWindows()
            return decision, info

        rois = finalise_rois(drawer.boxes, zoom_view, CAGE_LABELS, src_w, src_h)
        confirm_img = build_confirm_image(drawer.base, rois, disp_max[0], disp_max[1],
                                          enhanced=drawer.enhanced)

        verdict = None
        while verdict is None:
            cv2.imshow(WINDOW, confirm_img)
            key = cv2.waitKey(20) & 0xFF
            if key in (13, 10):
                verdict = "accept"
            elif key in (ord("r"), ord("R")):
                verdict = "redraw"
            elif key in (ord("e"), ord("E")):
                carry_enhanced = not carry_enhanced
                confirm_img = build_confirm_image(drawer.base, rois, disp_max[0],
                                                  disp_max[1], enhanced=carry_enhanced)
            elif key == 27:
                verdict = "skip"
            elif key in (ord("q"), ord("Q")):
                verdict = "quit"
            elif cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                verdict = "quit"

        if verdict == "accept":
            cv2.destroyAllWindows()
            return rois, info
        if verdict in ("skip", "quit"):
            cv2.destroyAllWindows()
            return verdict, info
        # else: redraw, loop again


# ---------------------------------------------------------------------------
# Encoding
# ---------------------------------------------------------------------------

def build_ffmpeg_command(ffmpeg, src: Path, rois, outputs, use_fps_mode: bool,
                         pad_to=None):
    """One decode pass, four crops, four outputs.

    With pad_to=(width, height) each crop is placed back at its original x/y on
    a black canvas of that size, so all four outputs share the source geometry
    and its coordinate system. Without it, each output is a tight crop.
    """
    n = len(rois)
    chains = [f"[0:v]split={n}" + "".join(f"[s{i}]" for i in range(n))]
    for i, r in enumerate(rois):
        step = f"[s{i}]crop={r['width']}:{r['height']}:{r['x']}:{r['y']}"
        if pad_to:
            # pad places the cropped image at x:y within the larger canvas, so
            # the cage lands exactly where it sat in the original frame.
            step += (f",pad={pad_to[0]}:{pad_to[1]}:{r['x']}:{r['y']}:black")
        chains.append(step + f"[o{i}]")
    filter_complex = ";".join(chains)

    cmd = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-stats",
           "-i", str(src), "-filter_complex", filter_complex]

    for i, out in enumerate(outputs):
        cmd += [
            "-map", f"[o{i}]",
            "-c:v", "libx264",
            "-crf", str(CRF),
            "-preset", PRESET,
            "-pix_fmt", PIX_FMT,
            "-an",
            "-movflags", "+faststart",
        ]
        # Preserve the source's frames one-for-one. Frame-index drift between a
        # cropped video and its source silently corrupts pose data downstream.
        cmd += (["-fps_mode", "passthrough"] if use_fps_mode else ["-vsync", "0"])
        cmd += [str(out)]

    return cmd


def output_dimensions(ffprobe: str, path: Path):
    """(width, height) of a written video, or None if it cannot be read."""
    if not ffprobe:
        return None
    try:
        out = subprocess.run(
            [ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries",
             "stream=width,height", "-of", "csv=p=0:s=x", str(path)],
            capture_output=True, text=True, timeout=60,
        ).stdout.strip()
        w, h = out.split("x")[:2]
        return int(w), int(h)
    except Exception:
        return None


def count_frames(ffprobe: str, path: Path) -> int | None:
    """Frame count from the container header, falling back to counting packets."""
    if not ffprobe:
        return None
    try:
        out = subprocess.run(
            [ffprobe, "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=nb_frames", "-of", "csv=p=0", str(path)],
            capture_output=True, text=True, timeout=120,
        ).stdout.strip()
        if out.isdigit() and int(out) > 0:
            return int(out)

        out = subprocess.run(
            [ffprobe, "-v", "error", "-select_streams", "v:0", "-count_packets",
             "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", str(path)],
            capture_output=True, text=True, timeout=1800,
        ).stdout.strip()
        if out.isdigit() and int(out) > 0:
            return int(out)
    except Exception:
        pass
    return None


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def log(handle, message: str):
    print(message)
    if handle:
        handle.write(message + "\n")
        handle.flush()


def main():
    parser = argparse.ArgumentParser(
        description="Split 2x2 multi-cage recordings into one video per cage."
    )
    parser.add_argument("folder", nargs="?", help="Folder of recordings. Omit to get a picker.")
    parser.add_argument("--redo", action="store_true",
                        help="Re-process recordings that already have output.")
    parser.add_argument("--tight", action="store_true",
                        help="Write tight crops instead of padding each cage back "
                             "onto a full-size black frame.")
    args = parser.parse_args()

    pad_outputs = PAD_TO_SOURCE_SIZE and not args.tight

    folder = Path(args.folder).expanduser() if args.folder else pick_folder()
    if not folder.is_dir():
        sys.exit(f"Not a folder: {folder}")

    ffmpeg, ffprobe = find_ffmpeg()
    use_fps_mode = ffmpeg_supports_fps_mode(ffmpeg)

    videos = list_videos(folder)
    if not videos:
        sys.exit(
            f"No videos found in {folder}\n"
            f"Looking for: {', '.join(sorted(VIDEO_EXTENSIONS))}"
        )

    out_dir = folder / OUTPUT_SUBFOLDER
    out_dir.mkdir(exist_ok=True)
    log_path = out_dir / "simple_ROI_extraction_log.txt"

    disp_max = screen_size()

    with open(log_path, "a", encoding="utf-8") as lg:
        lg.write(f"\n===== simple_ROI_extraction {__version__} | {datetime.now():%Y-%m-%d %H:%M:%S} =====\n")
        log(lg, f"Folder:  {folder}")
        log(lg, f"Output:  {out_dir}")
        log(lg, f"ffmpeg:  {ffmpeg}")
        framing = ("padded to the source size, cage in its original position"
                   if pad_outputs else "tight crops")
        log(lg, f"Output framing: {framing}")
        log(lg, f"Found {len(videos)} recording(s).\n")

        done = skipped = failed = 0

        for n, video in enumerate(videos, start=1):
            stem = video.stem
            outputs = [out_dir / f"{stem}_{label}.mp4" for label in CAGE_LABELS]

            if all(o.exists() for o in outputs) and not args.redo:
                log(lg, f"[{n}/{len(videos)}] {video.name} -- already done, skipping. "
                        f"(Use --redo to force.)")
                skipped += 1
                continue

            log(lg, f"[{n}/{len(videos)}] {video.name}")

            try:
                w, h, total, fps = probe_video(video)
            except RuntimeError as e:
                log(lg, f"    ERROR: {e}")
                failed += 1
                continue

            log(lg, f"    {w}x{h}, {total} frames, {fps:.2f} fps")

            vfr = variable_frame_rate(ffprobe, video)
            if vfr:
                log(lg, f"    NOTE: variable frame rate (nominal {vfr[0]:.2f} fps, "
                        f"actual average {vfr[1]:.2f} fps). Every frame is kept and "
                        f"indices stay aligned with the source, but frame number is "
                        f"not a constant time step in this recording.")

            try:
                log(lg, f"    Building reference image from {MEDIAN_SAMPLES} frames...")
                base, used = reference_image(video, total)
            except RuntimeError as e:
                log(lg, f"    ERROR: {e}")
                failed += 1
                continue

            result, info = draw_rois_for_video(video, base, w, h, total, disp_max)

            if result == "quit":
                log(lg, "    Quit requested. Stopping.")
                break
            if result == "skip":
                log(lg, "    Skipped by user.")
                skipped += 1
                continue

            rois = result
            for r in rois:
                log(lg, f"    {r['cage']:<12} x={r['x']:<5} y={r['y']:<5} "
                        f"w={r['width']:<5} h={r['height']}")

            # Save the coordinates before encoding, so the record survives even
            # if the encode is interrupted.
            record = {
                "script": "simple_ROI_extraction.py",
                "version": __version__,
                "created": datetime.now().isoformat(timespec="seconds"),
                "source_video": video.name,
                "source_width": w,
                "source_height": h,
                "source_frames": total,
                "source_fps": round(fps, 4),
                "source_nominal_fps": round(vfr[0], 4) if vfr else round(fps, 4),
                "reference_image": info.get("reference"),
                "reference_frame_index": info.get("frame_index"),
                "drawn_zoomed": info.get("zoomed"),
                "variable_frame_rate": bool(vfr),
                "output_mode": ("padded_to_source" if pad_outputs else "tight_crop"),
                "output_width": (w if pad_outputs else None),
                "output_height": (h if pad_outputs else None),
                "coordinates_match_source": bool(pad_outputs),
                "encoding": {"codec": "libx264", "crf": CRF, "preset": PRESET,
                             "pix_fmt": PIX_FMT, "audio": "stripped"},
                "rois": rois,
            }
            json_path = out_dir / f"{stem}_ROIs.json"
            json_path.write_text(json.dumps(record, indent=2), encoding="utf-8")

            pad_to = (w, h) if pad_outputs else None
            cmd = build_ffmpeg_command(ffmpeg, video, rois, outputs, use_fps_mode,
                                       pad_to=pad_to)
            how = f"padded to {w}x{h}" if pad_to else "tight crops"
            log(lg, f"    Encoding four videos in one pass ({how})...")

            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode != 0:
                log(lg, "    ERROR: ffmpeg failed.")
                log(lg, "    " + (proc.stderr or "").strip()[-1500:])
                failed += 1
                continue

            # Verify frame counts. A mismatch here is the bug that silently
            # breaks alignment between pose data and the original recording.
            src_frames = count_frames(ffprobe, video)
            problems = []
            expected_size = (w, h) if pad_outputs else None
            for out in outputs:
                if not out.exists() or out.stat().st_size == 0:
                    problems.append(f"{out.name} was not written")
                    continue
                if src_frames:
                    got = count_frames(ffprobe, out)
                    if got is not None and got != src_frames:
                        problems.append(
                            f"{out.name} has {got} frames but the source has {src_frames}"
                        )
                if expected_size:
                    dims = output_dimensions(ffprobe, out)
                    if dims and dims != expected_size:
                        problems.append(
                            f"{out.name} is {dims[0]}x{dims[1]}, expected "
                            f"{expected_size[0]}x{expected_size[1]}"
                        )

            if problems:
                log(lg, "    *** CHECK THESE OUTPUTS ***")
                for p in problems:
                    log(lg, f"      - {p}")
                failed += 1
            else:
                size_mb = sum(o.stat().st_size for o in outputs) / 1e6
                verified = f", {src_frames} frames each (verified)" if src_frames else ""
                log(lg, f"    Done. 4 videos, {size_mb:.0f} MB total{verified}.")
                done += 1

            log(lg, "")

        log(lg, "-" * 60)
        log(lg, f"Finished: {done} processed, {skipped} skipped, {failed} with problems.")
        log(lg, f"Output folder: {out_dir}")
        log(lg, f"Log: {log_path}")

    cv2.destroyAllWindows()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        cv2.destroyAllWindows()
        sys.exit("\nInterrupted.")
