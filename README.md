[README.md](https://github.com/user-attachments/files/31750799/README.md)
# simple_ROI_extractor

Tool built for the [Osman lab](https://www.albany.edu/biology/faculty/aya-osman) to create individual videos for each animal tested using a 2-by-2 box arena. User supplies 1 recording of 4 animals in their chambers, manually draws bounds of each chamber, then user gets 4 recordings, 1 per animal/chamber.

Currently, the user has to manually draw the bounds of each chamber because the camera is not in exactly the same position across all recordings. If/when this changes, this can be changed so each chamber's coordinates are supplied once before batch ROI extraction. That said, once ROIs are supplied everything is automated.

Intended workflow use case is pre-DLC pose-estimation so a single-animal network can be effectively used.

---

## One-time setup on the lab computer

**1. Install Python** (3.9 or newer) from [python.org](https://www.python.org/downloads/windows/).
On the first installer screen, tick **"Add python.exe to PATH"** before clicking Install.

**2. Open Command Prompt** (Start menu → type `cmd` → Enter) and install the two packages:

```
pip install opencv-python imageio-ffmpeg
```

`opencv-python` draws the boxes. `imageio-ffmpeg` supplies the video encoder and
needs no admin rights — if ffmpeg is already installed on the machine and on the
PATH, the script uses that instead and this package is just a safety net.

**3. Check it worked:**

```
python simple_ROI_extraction.py --help
```

If that prints usage text, setup is done.

---

## Running it

Put `simple_ROI_extraction.py` anywhere convenient. Then either:

```
python simple_ROI_extraction.py
```

and pick the folder of recordings in the dialog that opens, or pass the folder
directly:

```
python simple_ROI_extraction.py "D:\Recordings\2026-08-31"
```

It processes every video in that folder, one at a time.

### For each recording

First it builds a **reference image**: a per-pixel median of 15 frames spread
across the recording. Anything that moves — a hand, the template board, a animal —
appears in different places in different frames, so the median averages it away
and leaves a clean, empty view of the cages. This takes a few seconds and is
much easier to draw on than any single frame.

**Step 1 — frame the cage block.** Drag one loose box around the whole 2×2
array, then press Enter. This is only to zoom in; be generous, and don't worry
about precision here. (Press Enter without drawing anything to use the whole
frame.)

**Step 2 — draw the four cages.** Now zoomed in, the banner tells you which
cage to outline. Drag a box around each in turn: **top-left, top-right,
bottom-left, bottom-right**. Drag around the *inside* of the acrylic walls —
include the whole floor the animal can reach, but no wall belonging to a
neighboring cage. Crosshair lines follow the cursor to help line an edge up
with a wall on the far side of the image.

After the fourth box, press **Enter**. A check screen shows your boxes on the
image plus each crop on its own. Confirm each panel holds one whole cage, then
press **Enter** to encode or **R** to redraw.

Then it moves to the next recording.

### Keyboard Shortcuts

| Key | Step 1 | Step 2 (drawing cages) | Check screen |
|-----|--------|------------------------|--------------|
| **Enter** | accept the block | continue (once 4 drawn) | start encoding |
| **U** | undo | undo the last box | — |
| **R** | — | clear all boxes | go back and redraw |
| **E** | enhance the view | enhance the view | enhance the view |
| **M** | median reference | median reference | — |
| **N** / **B** | a later / earlier real frame | a later / earlier real frame | — |
| **F** | — | start over from step 1 | — |
| **Esc** | skip this recording | skip this recording | skip this recording |
| **Q** | quit | quit | quit |

Two of these matter more than the rest:

**E — enhance.** Under red or infrared light these recordings are a nearly
uniform red field, and the acrylic walls are almost invisible. **E** converts
the view to grey and stretches local contrast, which makes the walls stand out
clearly. It changes only what's on screen — the videos that get written are
never touched by it.

**M / N / B — which image you draw on.** The median composite is the default and
is usually what you want. If you'd rather see a real moment from the recording,
**N** and **B** step forward and back through actual frames; **M** returns to
the median. Boxes you've already drawn are kept when you switch.

---

## What You Get

Everything lands in a `cropped` subfolder inside the folder of recordings:

```
D:\Recordings\2026-08-31\
    session_01.mp4
    cropped\
        session_01_topLeft.mp4        <- all four the same size as the source,
        session_01_topRight.mp4          each with one cage in its original
        session_01_bottomLeft.mp4        position and black everywhere else
        session_01_bottomRight.mp4
        session_01_ROIs.json
        simple_ROI_extraction_log.txt
```

**`_ROIs.json`** records the exact pixel coordinates used for that recording,
along with the source resolution, frame rate, which reference image the boxes
were drawn on, and whether the source was variable frame rate. Keep it. It is
how you check months later what a crop actually covered, and how you reproduce
a crop exactly if a video is lost.

**`simple_ROI_extraction_log.txt`** accumulates a line-by-line record of every run.

---

## Output Framing

**By default every output is the same size as the source** (1920×1080 for your
recordings). Each cage sits at its **original position** in the frame and
everything else is solid black.

Two consequences worth knowing:

- **All four videos share one geometry.** Without this they'd differ — on your
  template recording the cages come out 276×280, 256×280, 276×250 and 256×250,
  because the camera isn't perfectly centered over the arena resulting in a mild perspective angle.
- **Coordinates are unchanged.** A point at (812, 305) in an output is (812, 305)
  in the original recording. Pose data maps straight back with no offset
  arithmetic, and DeepLabCut output from different cages is directly comparable
  without bookkeeping about where each crop came from.

The black area is genuinely black: on the test recording over 99.9% of it is
exactly zero, and **no part of a neighboring cage is ever visible** — every
other cage region reads exactly 0. H.264 leaves a faint ringing halo within
about 8 pixels of the cage edge, peaking around 8/255. It's invisible and
harmless.

Black compresses to almost nothing, so padding actually made the files *smaller*
in testing (7.5 MB versus 9.0 MB for tight crops). It does cost encoding time —
roughly 2.5× — because there are more pixels to write.

### If you'd rather have tight cropped outputs (i.e., no black padding around each cage):

```
python simple_ROI_extraction.py "D:\Recordings\2026-08-31" --tight
```

Each output is then only as big as its own cage. 

I've included this on the off-chance you are not subsetting the coordinates of the entire arena during the inference step. Feel free to disregard this feature if you are/have been telling DLC that it only needs to run inference within the bounds of the actual arena. 

That said, if you perform inference using the recorded frame resolution (1920x1080) then you might want this if you run into issues with **DeepLabCut throughput**. A padded 1920×1080 frame is about 27× more pixels than a 276×280 crop, most of which will be black. Because DLC has to push all of those pixels through the network (assuming you're not performing inference on a supplied subset), training or inference can be slow or even hit GPU memory limits.
To circumvent that, you have the lever `--tight` available to you. WARNING: This will come at the cost of creating four differently-sized videos whose coordinates are offset from the source.

The mode used is recorded in each `_ROIs.json` as `output_mode`, along with
`coordinates_match_source`, so you can always tell which way a video was made.
To change the default permanently, set `PAD_TO_SOURCE_SIZE = False` at the top
of the script.

---

## Notes On the Output

The videos are H.264, CRF 17, `yuv420p`, no audio — chosen to be read reliably
by DeepLabCut.

**Frame counts are preserved exactly and verified after every encode.** Each
output has the same number of frames as the source, so frame *n* in a cropped
video is frame *n* in the original. If that check ever fails the script says
`*** CHECK THESE OUTPUTS ***` and names the file. Do not use a video that
triggers that warning for pose estimation — the frame indices in the resulting
pose data would not line up with the original recording.

Crop dimensions are forced to even numbers, which H.264 requires. A box drawn
with an odd width is silently shrunk by one pixel.

### Variable frame rate

If a recording was captured at a variable frame rate, the log says so and the
JSON records it. The crop is unaffected — every frame is kept and frame *n*
still matches frame *n* of the original — but in such a recording the gap
between consecutive frames is not constant, so frame number is not a reliable
proxy for elapsed time. Anything computed in units of time from pose data
(velocity, latency, bout duration) should use frame timestamps rather than
assuming a fixed frame rate.

### Changing the encoding

The settings sit at the top of `simple_ROI_extraction.py` under `# Settings`:

- `CRF = 17` — lower is higher quality and larger files, higher is smaller and
  lossier. 15–18 is a sensible range; 23 is noticeably soft on fine whiskers.
- `PRESET = "medium"` — `"fast"` roughly halves encoding time at a modest size
  cost; `"slow"` gives smaller files for the same quality.
- `MEDIAN_SAMPLES = 15` — how many frames the reference image is built from.
  More is cleaner but slower.
- `CLAHE_CLIP` / `CLAHE_TILES` — strength of the **E** enhancement.
- `REFERENCE_FRAME_POSITION = 0.10` — where **N** starts when you switch to
  real frames.
- `PAD_TO_SOURCE_SIZE = True` — pad each output back to the source dimensions.
  Set to `False` for tight crops by default (same as passing `--tight`).
- `CAGE_LABELS` — the filename suffixes, and the order you're asked to draw.

---

## Re-running

Recordings that already have all four outputs are **skipped**, so a batch
interrupted halfway can simply be re-run and it will pick up where it stopped.

To force everything to be re-cropped from scratch:

```
python simple_ROI_extraction.py "D:\Recordings\2026-08-31" --redo
```

To redo a single recording, delete its four outputs from `cropped\` and run
again.

---

## Troubleshooting

**"Could not find ffmpeg":**
Run `pip install imageio-ffmpeg`. No admin rights needed.

**"OpenCV is not installed":**
Run `pip install opencv-python`.

**`python` is not recognized:**
Python was installed without being added to PATH. Either re-run the installer
and tick that box, or use `py` instead of `python`.

**"The image window is bigger than the screen / cut off.":**
The script scales to the detected screen size. If that comes out wrong, lower
`MAX_DISPLAY_W` and `MAX_DISPLAY_H` at the top of the script.

**"The cages are too small to draw on accurately.":**
Make the step 1 box tighter around the cage block. Step 2 zooms to whatever you
framed, so a tighter box means a bigger, more precise drawing view. Press **F**
in step 2 to go back and reframe.

**"I can't see the cage walls.":**
Press **E**. Under red lighting the raw view is nearly featureless; the enhanced
view usually makes the walls obvious. If the reference image still looks wrong,
press **N** a few times to look at real frames instead.

**"No videos found":**
The script looks for `.mp4 .avi .mov .mkv .m4v .mpg .mpeg .wmv`. Add other
extensions to `VIDEO_EXTENSIONS` at the top of the script if needed.

**"Nothing happens when I click.":**
Click *inside* the image, not on the banner strip at the top. Very small drags
are ignored on purpose, so stray clicks don't register as boxes.

**One output is flagged with `*** CHECK THESE OUTPUTS ***`:**
The frame count didn't match, or a file wasn't written. Delete that recording's
outputs and run again with `--redo`. If it recurs, the source file is likely
damaged — check it plays through to the end.
