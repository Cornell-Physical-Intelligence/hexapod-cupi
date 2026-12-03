# Sensor head: a low yoke for the Mid-360 and the Gemini 336

One laser-cut plate in the shape of a yoke. Its spine is as wide as the camera: the lidar bolts onto it over the
Jetson, and its front end turns up 65° to carry the camera. A strap each side crosses the deck ring square to the side
wall and folds down outside it, where two M3 screws go into new PEM nuts in the wall of a long front side panel. The
straps' rear edges run on to meet behind the lidar, so the back of the plate is one swept line from wall to wall.

The top and bottom plates are not touched. There is no cover; that idea was dropped on 23 November 2026.

Renders are in `out/renders/`. The sensors and the Jetson in them are the real CAD.

## How low it sits

| | Above the deck | Above the ground | First version (on 80 mm posts) |
|---|---:|---:|---:|
| Top of the lidar | 63 mm | 223 mm | 147 mm above the deck |
| Top of the camera | 39 mm | 198 mm | 110 mm above the deck |
| Camera lens | 15 mm | 174.5 mm | 81 mm above the deck |
| Plate | 3.2 mm | 163 mm | 84 mm above the deck |

The lidar cannot go lower without sinking it into the body: it is 60 mm tall and sits on the 3.2 mm plate.

## What the camera still sees

The camera has to sit back from the nose to work this low. At the nose tip the front footholds are 59° off to the
side, outside its 90° view. Set back 45 mm, over the deck's end rim, they come back into view. Results from
`low_profile_study.py`, for the 6 cm circle where each front foot lands, measured in the last 4 cm before it lands:

| Lens position | Flat ground | 3 cm bump under the foot | 6 cm rock under the foot |
|---|---:|---:|---:|
| First version, 81 mm above the deck at the nose | 100% | 100% | 99% |
| **This head, 15 mm above the deck, set back** | **100%** | **99%** | **84%** |
| Same height at the nose tip | 83% | 47% | 12% |
| Under a folded lip at the nose, below the deck | 45% | 17% | 0% |

- Spare minimum depth on flat ground: 11.9 cm beyond the camera's 0.10 m limit (15.1 cm before).
- Ground in view from 9 cm ahead of the body. The view has no far edge on flat ground; the study's grid ends 1.5 m out.
- Every foothold of every leg is seen before the foot lands. The middle and rear feet land 0.42 m and 0.60 m after
  their ground was last in view (0.42 m and 0.58 m on the first version).
- The plate and the cables change none of this.

## What the lidar still sees

The lidar's optical centre is 209.5 mm above the ground. The robot's own body and legs block 1.0% of its view, all of
it more than 3° below horizontal. The head adds nothing: the plate's highest point is 2.2° under the lidar's lowest
beam, and the camera's top is 1.7 mm under it. On the tall mount nothing was blocked.

## The plate

| | |
|---|---|
| File | `out/sensor_head_plate.step` (formed part, preferred) or `out/sensor_head_plate_flat.dxf` (flat, bend lines dashed on layer `BEND`) |
| Material | 5052 H32 aluminium, 0.125 in (3.175 mm) |
| Bends | three: the camera tongue 65° up (90 mm long), and a flange each side 90° down (37 mm long) |
| Flat size | 265 × 121 mm |
| Holes | 4 × Ø3.4 (lidar), 2 × Ø3.4 (camera), 4 × Ø3.9 (M3, in the flanges) |
| Finish | deburr, then black Type II anodise (optional) |
| Extra services | none: no tapping, countersinking or pressed hardware |
| Mass | 144 g |

Checked against SendCutSend's published rules for this material:

| Rule | Limit | This part |
|---|---:|---:|
| Formed flange length | ≥ 12.09 mm | 30.8 mm (sides), 38.0 mm (tongue) |
| Channel: distance between the two side flanges | ≥ 62 mm (twice the flange) | 198 mm |
| Cut features from a bend centreline | ≥ 8.0 mm (half the 0.630 in die) | 11.9 mm |
| Hole diameter | ≥ 3.18 mm (one thickness) | 3.4 mm |
| Hole edge to part edge | ≥ 6.35 mm (two thicknesses) | 6.4 mm |

Every bend runs the full width of the piece it bends, so none needs relief cuts. The flange holes are 0.9 mm larger
than the screws, so the plate settles on the ring before they are tightened. The plate has not been uploaded for a
quote, so SendCutSend's own checker has not seen it.

## The side panel change

`BODY SIDE PANEL LONG` gets four Ø4.22 mm holes for M3 PEM nuts through its wall, at ±6 mm and ±26 mm from its centre
and 15 mm above mid height. The file is `out/body_side_panel_long_with_nuts.step`.

- Only the two long panels at the front need the nuts. One part fits both sides, which is why there are four holes
  and each side uses two.
- The holes are above mid height, so the panel now has a top. Fit it nuts-high.
- The new holes are 8.4 mm from the panel's bend line, against SendCutSend's 8.0 mm.
- Nothing else on the robot changes. The deck ring sits 6.5 mm inside the side walls, which leaves room for the
  straps to pass over it and down the outside.

## The cables

Both are drawn at the length they are sold in, with the slack coiled in the bay between the battery and the Jetson.
The Jetson's ports face the body centre.

| | Livox Mid-360 | Orbbec Gemini 336 |
|---|---|---|
| Cable | Livox Aviation Connector 1-to-3 Splitter Cable | USB-C to USB-A, from the camera's box |
| Length | 1.5 m | 1 m |
| At the sensor | M12 A-coded 12-pin female plug, 41 mm long, Ø14.5 mm nut | USB-C plug in the camera's end pocket, 20.5 mm proud of the camera |
| At the Jetson | RJ45 into the Ethernet jack; power and function leads left in the bay | USB-A into a USB port |
| Slack coiled | about 1.2 m | about 0.6 m |

Neither maker publishes a drawing of its cable. The M12 plug follows the Finecables MA12F drawing, the make Livox
names for the mating connector. The USB-C plug is drawn at the USB Type-C limit for a plug body (12.35 × 6.5 mm).
Cable diameters (7 mm and 4.5 mm), the splitter and the point where the Livox cable splits are typical values, not
published ones. Livox describes this splitter cable as a test and debugging part and recommends a custom cable for
demanding use.

## The camera and Jetson models

- Orbbec's STEP holds the housing and the internal optical stack; the stack's lens modules are drawn poking through
  the front window. `prepare_camera.py` keeps the housing only: 89.5 × 25.0 × 30.7 mm, against Orbbec's published
  90 × 25 × 30.7 mm.
- The Jetson Orin Nano dev kit is taken from the robot's own STEP by `extract_jetson.py`. Of its 1,176 solids, two
  (the dual USB-A shells) make the mesher hang and are drawn as boxes of the right size.

## Hardware and assembly

| Qty | Part | Where |
|---:|---|---|
| 4 | M3 self-clinching nut (PEM S-M3 or equal) | two in the wall of each long front side panel |
| 4 | M3 × 10 button head | flanges into the side panels |
| 4 | M3 × 8 socket head with washer | lidar, from under the plate (its threads are 5 mm deep) |
| 2 | M3 × 6 with washer | camera, through the tongue into its back (threads about 3 mm deep, 0.4 N·m) |

1. Fit the two long front side panels that carry the nuts.
2. Bolt the lidar to the plate from below, on the bench. Its connector points toward the middle of the body.
3. Set the plate on the deck ring and put two M3 × 10 screws through each flange into the side panel.
4. Bolt the camera to the tongue from behind with a long 2.5 mm hex key, passing beside the lidar's dome. A 3 mm
   shaft has a straight path to both screws; a 6 mm driver shaft touches the lidar.
5. Plug in both cables and coil their slack in the bay.

## Balance

With the head and cables fitted the robot weighs 8.75 kg and its centre of mass sits within 1 mm of the body
centre along its length. Without them it is 8.11 kg and 7.8 mm toward the rear. The centre of mass rises 3.4 mm.
Masses used: plate 144 g, lidar 265 g, camera 99 g, about 129 g of cable and plug at an assumed 1.5 g/cm³, and 4 g of
screws. `../urdf_update/out/hexapod_mkii_step_20261122_with_sensor_head.urdf` is the robot model with the head on it.

## Clearances in the CAD

- No solid overlaps between the plate, cables, sensors, deck ring, top plate, side panels, battery and Jetson mounts.
- Flanges to the side walls: 0.3 mm each side before the screws pull them in.
- Nearest leg, walking and over the full hip swing: flanges 17 mm, camera 22 mm, lidar 46 mm.
- USB cable to the plate: 2.1 mm.

## Not checked

- Heat. The spine sits across the Jetson's bay, 17 mm above the Jetson, and carries the lidar's heat. The rest of
  the bay is open. Nothing was simulated or measured.
- Stiffness. The plate spans 198 mm between the walls and rests on the ring. Its resonance with 0.5 kg on it has
  not been calculated or tested.
- Neither the plate nor the modified side panel has been uploaded to SendCutSend.
- SendCutSend bends to ±1°. One degree moves the camera's top about 0.6 mm, inside the 1.7 mm under the lidar's beam.
- The Gemini 336's 0.10 m minimum depth is the datasheet figure and has not been bench-checked.
- Orbbec's [product page](https://www.orbbec.com/products/stereo-vision-camera/gemini-336/) gives a depth range of
  0.10 m to over 20 m and an optimal range of 0.26 m to 3 m. On flat ground the front footholds are 0.22 m from the
  camera: inside the range, closer than the optimal range. Depth quality at that distance has not been measured.
- The repository takes −Y as forward. This head makes the Jetson end (+Y) the front, as the team decided on
  22 November 2026, so the walking direction has to be set to match in software.
- The URDF with the head still carries the Jetson as a box.

## Files

- `sensor_head.py`: the plate, the sensors' placement and the side panel change. Every dimension is a constant at the top.
- `cables.py`: the two cables. `build_all.py`: the full assembly and the meshes.
- `prepare_camera.py`: cuts Orbbec's STEP down to the housing.
- `extract_parts.py`, `extract_jetson.py`, `robot_parts.py`: exact robot parts, and the real Jetson, from the MKII STEP.
- `low_profile_study.py`: the camera comparison above. `check_head.py`: views, clearances and overlaps.
- `export_scene.py`, `render_head.py`: mesh export and Blender render.
- `vendor_cad/` holds the downloaded Livox Mid-360 and Orbbec Gemini 336 STEP files. `extract_jetson.py` rebuilds
  `robot_cad/jetson/` from the team's robot STEP.
- `build_all.py` writes `out/sensor_head_assembly.step` locally with the plate, sensors, screws and cables in the body frame.
- `out/sensor_head.json`, `out/check_head.json`, `out/cables.json`, `out/low_profile_study.json`: the numbers quoted here.

```bash
python fetch_vendor_cad.py
python prepare_camera.py vendor_cad/orbbec_gemini-336_asm_v2.0.stp vendor_cad/orbbec_gemini-336_housing.step
python extract_parts.py "HEXAPOD MKII ASSY.step" <inventory.json> robot_cad
python extract_jetson.py "HEXAPOD MKII ASSY.step" <inventory.json> robot_cad/jetson
python sensor_head.py out vendor_cad
python build_all.py out vendor_cad
python check_head.py <candidate.urdf> <stance.json> out ../sensor_mount_study vendor_cad
```
