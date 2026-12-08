# Sensor mount study: nose depth camera and top lidar on the MKII CAD

Checked on 22 November 2026 against the approved model `hexapod_mkii_updated_v1` (mass-corrected URDF, 59 meshes).
The question: which depth camera, mounted where, measures the ground where the front feet land, and how high the
lidar must sit to see past the robot.

## Superseded for the build: see `../sensor_head/`

Later on 22 November the team set two rules that this study had not assumed: the robot must keep a low profile, and
the Jetson end is the front. The built layout is in `../sensor_head/README.md`: the same Gemini 336, 15 mm above the
deck and 45 mm back from the nose, with the Mid-360 straight on the deck. Everything below is the nose-tip study as it
was run, with the camera at the battery end, and it still holds for that position.

## Narrowed result on the 22 November CAD

Re-run with `narrow_down.py` on the candidate URDF rebuilt from the 22 November STEP export (`../urdf_update/`). Each
rig is placed at the lowest lens height that keeps 5 cm of spare minimum depth with a 6 cm rock under the foothold.

- **One depth camera:** Orbbec Gemini 336 on the nose, lens 0.24 m above ground, pitched 45° down. Spare +15 cm on
  flat ground and +11 cm with the rock. It sees 0.06 to 1.08 m ahead of the lens.
- **Or two ordinary cameras as a stereo pair:** rectified view about 120°, lenses 60 mm apart, lens 0.16 m above
  ground, pitched 40° down. Spare +10 cm and +7 cm. Depth noise about 0.4 mm at the foothold and 15 mm at 1 m. The
  cameras must expose together, and the matching runs on the Jetson.
- **Lidar:** Livox Mid-360 over the Jetson, 0.125 m behind centre. Its optical origin sits 0.32 m above ground with
  the depth camera, or 0.25 m with the stereo pair. A GNSS antenna over the battery fits up to 10 cm tall with the
  depth camera; with the stereo pair an antenna taller than 3 cm pushes the lidar up.

**Decision, 22 November 2026:** the team chose the one-depth-camera layout with the Gemini 336. In the body frame
(forward is −Y, up is +Z, origin 0.0978 m above ground) the lens sits at (0, −0.245, +0.142) m and the lidar's optical
origin at (0, +0.125, +0.222) m.

The sections below are the first pass on the approved model, which the re-run reproduces.

## Result

The front footholds sit 59° off to the side of a camera on the nose and only 0.26–0.30 m from its lens. A camera
needs both a short minimum depth and a wide enough sideways view to measure them.

| Rig | Lens height | Pitch down | Min-depth margin, flat / 6 cm rock | Valid view ahead of lens | Front feet in view while on the ground |
|---|---|---|---|---|---|
| One Gemini 336 | 0.24 m | 45° | +15 cm / +11 cm | 0.06 m to 1.08 m | none |
| Two Gemini 336, each yawed 20° outward | 0.18 m | 40° | +13 cm / +9 cm | 0.08 m to 1.47 m | every sample |
| One Luxonis OAK-D Pro W at 640 × 400 | 0.20 m | 40° | +9 cm / +5 cm | 0.04 m to over 1.5 m | 80% of samples |
| One Gemini 345Lg | 0.24 m | 45° | +6 cm / +2 cm | 0.03 m to over 1.5 m | none |
| Two Gemini 336L (IP65), each yawed 20° outward | 0.24 m | 50° | +11 cm / +6 cm | to 0.82 m | none |
| One RealSense D455 | any up to 0.32 m | any | never reaches the footholds | | |

- "Margin" is how much larger the camera's minimum depth could be before it stops measuring 95% of both front
  touchdown patches (3 cm radius) in the last 4 cm of travel before the foot lands.
- A single camera with a 90° lens cannot see both patches at all below a 0.24 m lens height. A 104° lens
  (345Lg) sees them from 0.20 m, but its 0.19 m minimum depth leaves almost no margin.
- The OAK-D Pro W row assumes a 0.13 m minimum depth, worked out from its 127° lens and 75 mm baseline. Luxonis
  lists about 0.20 m at best, which would leave it no spare at that height.
- A custom stereo pair can sit at deck height (lens 0.16 to 0.18 m) if its rectified view is at least 110° wide and
  its minimum depth is about 0.10 m. `single_camera_study.py` holds that sweep.
- Every rig sees all six feet's patches at some earlier point in straight walking. The middle feet land on ground
  last seen about 0.32 m of travel earlier, the rear feet about 0.56 m.

Lidar (Livox Mid-360, field of view −7° to +52°), mounted over the body centre:

- Its optical origin must be at least 0.24 m above ground (8 cm above the deck) to see past the deck and the
  swinging legs. At 0.22 m the legs clip 0.3% of the view.
- With the two cameras at 0.18 m, 0.24 m still clears them. With one camera at 0.24 m the origin must rise to 0.30 m.
- Moving the lidar up to 0.15 m along the centreline costs 1 to 2 cm of height. Nearer the nose it can sit lower:
  0.28 m at 0.15 m forward of centre, against 0.32 m at 0.15 m behind, with the camera at 0.24 m.
- Anything beside the lidar must stay under its lowest beam: 1.2 cm below the optical origin per 10 cm of distance.

Model facts used: deck top 0.159 m above ground, belly 0.093 m, front face 0.225 m ahead of the body origin,
highest leg point during the gait 0.182 m, front feet at ±0.165 m lateral and 0.304 m ahead.

![Coverage maps](out/fig2_coverage_maps.png)
![Minimum depth against lens height](out/fig1_min_depth_vs_height.png)

## Method

1. Parse the URDF and binary STLs, pose the legs with numerical inverse kinematics through a tripod gait
   (8 samples per cycle, 8 cm stance travel, 3 cm lift). Forward kinematics reproduces the repo's recorded neutral
   feet to 0.0 mm.
2. Sample the posed surface at about 1 mm (1.8 million points) and splat it into an angular range buffer around
   each lens.
3. For each 5 mm ground cell, test occlusion by the robot, the frustum of both stereo imagers, and the depth along
   the optical axis. Repeat with the ground raised 3 cm and 6 cm.
4. For the lidar, cast its field of view from candidate origins and mark any direction the robot or cameras block.

Camera fields of view, baselines and minimum depths are the makers' published figures, entered in `CAMERAS` in
`mount_study.py`.

## Limits

- Occlusion is over-estimated by about 5 mm at shadow edges (the self-test disc shadow comes out 11.7% large).
- Straight walking only. Turning in place and sidestepping put feet on ground no forward camera has seen.
- Level body. Body pitch, roll and height changes are represented only by the raised-ground cases.
- Occlusion is tested from the camera centre, not separately for each stereo imager.
- Nothing here is measured on hardware. The Gemini 336's 0.10 m minimum depth may apply only at reduced resolution.
- The Mid-360's optical origin sits partway up its housing; take that offset from the Livox drawing when sizing
  the riser.

## Re-run

The model is read from a checkout of the repo's `robot/` folder (`active_model.json` plus `hexapod_mkii_updated_v1/`
with `urdf/`, `meshes/` and `stance.json`). Needs Python 3.11+, `numpy` and `matplotlib`.

```bash
python mount_study.py <path>/robot/hexapod_mkii_updated_v1 out --selftest
python make_figures.py <path>/robot/hexapod_mkii_updated_v1 out
python single_camera_study.py <path>/robot/hexapod_mkii_updated_v1 out
python narrow_down.py <model.urdf> <stance.json> out
python build_page_data.py <model.urdf> <stance.json> out ../sensor_head <page dir>   # builds the study page for the low-profile head
```

`out/sweep.json` holds every rig, camera, height and pitch that was evaluated, plus the lidar table.
