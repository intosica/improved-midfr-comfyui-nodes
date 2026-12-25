# Image BBox Layout (MOSS)

Category `image/layout`. Outputs: `image`, `painted`, `prompt`, `boxes`, `passes`, `cuts`.

1. Click the upload box (or drop an image). It is resized to `max_megapixels` with sides snapped to 16, which is what MOSS-Image needs.
2. Click **Edit boxes & mask** (or the picture) to open the full-screen editor, modelled on Invoke's canvas without layers. It sits outside the node graph, so it stays smooth.
   - **Box** (`C`): drag to draw a box, drag a box to move it, drag a handle to resize. Edges snap to 16 px of the output size and the box size is shown. Type each box's prompt in the side panel; **Strength**, **Feather** (px the box blends out over) and **Context** (px of picture around the box the model sees in per-box passes) are per box too; leave Feather / Context blank for auto.
   - **Cut** (`X`): draws a red, dashed subtraction box. It removes its area from every box it overlaps (in the `boxes` mask and in each Invoke Edit Boxes pass) and gets no prompt of its own. **Subtract** in the side panel turns any box into a cut box and back. Normal boxes are never red.
   - **Brush** (`B`) / **Eraser** (`E`): paint where the edit should happen (shown in magenta). `[` and `]` change the brush size.
   - **Pan** (`V`, hold `Space`, or middle/right-drag), mouse wheel to zoom, `0` to fit.
   - `Ctrl+Z` undo, `Ctrl+Shift+Z` / `Ctrl+Y` redo, `Delete` removes the selected box, `Esc` or **Done** closes. Changes apply live; the mask is saved when you close.
3. The whole-image description goes in the `prompt` box, hidden by default: open the ⚙ menu and tick **Show prompt box instead of boxes** to use it.

`prompt` is MOSS-Image's layout prompt, the same JSON ComfyUI's built-in *MOSS-Image Layout Prompt* node makes (pixel coordinates of the resized image, origin at the canvas centre, `[ymin, xmin, ymax, xmax]`):
```json
{"summary":{"caption":"a travel poster"},
 "items":[{"label":"object","caption":"big mountain","bbox":[-192,-288,384,288]}],
 "bbox_coord_space":"abs_centralized","bbox_format":"yxyx"}
```
**With no boxes, `prompt` is just the text you typed**, so it can go straight into the text encoder either way. Turn MOSS-Image's prompt upsampler off when using layouts (it rewrites them). Layout prompting is marked experimental by MOSS-Image ([format reference](https://github.com/OpenMOSS/MOSS-Image/blob/main/USERGUIDE.md)).

## Masks
- `boxes`: the boxes minus the red cut boxes, each fading out past its edge over its feather: the box's own **Feather**, or auto when blank. Auto = 3.6 × √(box's smaller side) × **auto_percent** / 100, so a smaller box gets a larger share (144 px box → ~43 px, 240 px title box → ~56 px, full-height box ~106 px). **auto_percent** (on the node, 0–200, default 100) also scales the auto context of per-box passes; 0 = hard edges, no extra context. Feed this to **Invoke Inpainting (MOSS)** as `box_mask`.
- `cuts`: what the red cut boxes took out of the boxes. Feed it to Invoke Inpainting's `cut_mask` and leave `cut_mode` on **keep subject in front**: the boxes are then drawn whole (a title stays one word) and only the subject inside the cut (found with RMBG-2.0, which is downloaded to `models/RMBG/RMBG-2.0` the first time if ComfyUI-RMBG has not already put it there) is pasted back over it, so the title runs behind a head. Without `cut_mask` the cut is a plain hole in the box, and text drawn across it comes out broken. Per-box mode (`passes`) does the same from the passes themselves.
- `painted`: only what you painted, no grow or feather. Paint it in the editor (Brush / Eraser). It is saved as a small mask file, not in the image. Feed this to **Invoke Inpainting (MOSS)** as `inpaint_mask`.
Anything transparent in the uploaded image, and the optional `mask` input, are merged into `painted`. (Older versions also had a grown/feathered `mask` output; it was removed. Old workflows still load.)

## Boxes from agents or other nodes
Connect a STRING to the optional `bbox_json` input and it is used instead of the editor's boxes (when not empty). Same JSON as the hidden `bbox_data` widget, coordinates 0..1 from the top left:
```json
[{"x": 0.02, "y": 0.03, "w": 0.96, "h": 0.15, "caption": "large bold title text reading \"PRISM MAG\""},
 {"x": 0.44, "y": 0.03, "w": 0.41, "h": 0.17, "subtract": true}]
```
`caption` = the box's prompt, `strength` = 0..1 or null, `feather` / `context` = px or null (null = auto), `subtract: true` = red cut box. A script can also just set `bbox_data` in the workflow (the editor then shows the boxes).

Tests (Pillow, numpy): `python -m unittest discover -s tests`.

Uploads larger than 1.5 MP are shrunk in the browser when added (the node only works at `max_megapixels` anyway, and big files are slow to edit). Transparency is kept.

The ⚙ menu (top right of the node) also has **Show prompt box instead of boxes**: it swaps the editing controls for a plain prompt box (and back); the picture stays. The box editor is the default; the choice is saved with the workflow.
