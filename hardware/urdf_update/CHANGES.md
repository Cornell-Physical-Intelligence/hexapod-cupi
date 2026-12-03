# Candidate URDF from the 22 November 2026 STEP export

Built from `HEXAPOD MKII ASSY.step` (Onshape export stamped 2026-11-22 22:08 UTC, 69.5 MB, 3,111 part instances)
against the approved model `hexapod_mkii_updated_v1`. This is a candidate for review. The approved model and the
repository are untouched.

## Result

The joints did not move, so the URDF keeps the approved joints unchanged. Only the masses and the part geometry are new.

| Link | Approved / kg | Candidate / kg | Change | Centre of mass moves |
|---|---:|---:|---:|---|
| body | 1.9088 | 2.4901 | +581 g | 25.4 mm, toward the battery end |
| each coxa | 0.5012 | 0.5011 | −0.1 g | 0.3 mm |
| each femur | 0.3025 | 0.3077 | +5.2 g | 0.5 mm |
| each tibia | 0.1225 | 0.1272 | +4.7 g | 1.3 mm |
| **Total** | **7.4661** | **8.1063** | **+640 g** | |

Body inertia about its centre of mass goes from (0.0382, 0.0140, 0.0495) to (0.0454, 0.0126, 0.0554) kg·m² (Ixx, Iyy, Izz).
The body's centre of mass is now 25.3 mm from the body origin toward the battery end (−Y), because the battery is
heavier than the Jetson at the other end. The team set the Jetson end as the front on 22 November 2026, so that is
25.3 mm toward the rear. The repository's own convention still calls −Y forward.

## What changed in the CAD

New parts:

- 13S 2 Ah battery pack, its holder, two straps and six screws, inside the body 0.09 to 0.16 m from centre toward −Y (the rear).
- Jetson Orin Nano Super dev kit on a two-part mount, inside the body 0.08 to 0.17 m from centre toward +Y (the front).
- A 1 mm aluminium top plate under the top enclosure.
- 18 XT30 2+2 connectors with wire stubs, one per motor, and six nylon cable clamps.

Changed parts:

- Top and bottom enclosure: now nylon, and about 5% less volume than in the approved model.
- Bottom plate: now a 1 mm sheet across the whole body.
- Tibia: 3.5% more volume, same length, same toe.
- Small changes to the coxa and femur plates.
- Fasteners: 599 instead of 646, with several lengths changed.

Unchanged: the 18 RobStride 05 motors, the 18 idler bearings, every joint axis. Leg parts sit 0.45 to 0.78 mm further
along their pitch axes than before, which does not move the axes.

## Body link, part by part

| Part | Mass / g |
|---|---:|
| Battery pack | 636 |
| Side panels, 4 long and 2 short | 536 |
| Bottom plate, 1 mm aluminium | 237 |
| Jetson dev kit | 174 |
| Fasteners | 168 |
| Bottom enclosure, nylon | 164 |
| Top enclosure, nylon | 161 |
| Motor output parts, flanges and inserts | 152 |
| Battery holder and straps | 111 |
| Top plate, 1 mm aluminium | 86 |
| Jetson mounts | 64 |

## Materials

Stated by the team on 22 November 2026:

| Part | Material | Density used | Mass |
|---|---|---:|---:|
| Top enclosure, 5 mm | nylon | 1181 kg/m³ | 161 g |
| Bottom enclosure, 5 mm | nylon | 1181 kg/m³ | 164 g |
| Top plate, 1 mm | aluminium | 2680 kg/m³ | 86 g |
| Bottom plate, 1 mm | aluminium | 2680 kg/m³ | 237 g |

The nylon density is the one the approved model uses for the nylon tibia, and the parts are taken as solid. The
aluminium is taken as 5052. The statement named "the 1 mm plate"; both 1 mm plates are treated as aluminium.

Still assumed:

| Part | Assumed | Mass |
|---|---|---:|
| Jetson mounts | solid PETG | 64 g |
| Battery holder and straps | solid nylon, per the October BOM review | 111 g |
| Battery pack | 1712 kg/m³, the density set in Onshape | 636 g |
| Jetson dev kit | 174 g, a figure from NVIDIA's forum, spread over its volume | 174 g |
| Tibias | solid nylon, as approved | 88 g each |
| Motors | 191 g each, the published nominal | 3,438 g |
| Connectors | nylon, brass and wire stubs | 2 g each |

Every density is in `materials.json`.

## Checks

- The mass arithmetic reproduces the approved model from its own parts: link masses exact, centres of mass within
  4 µm, inertias within 0.03%.
- Every joint axis in the STEP, measured through the bearing centres, lies within 0.10 mm and 0.0002° of the
  approved axis. Link offsets measure 49.000 mm and 73.502 mm, the approved values.
- Two independent anchor parts per link give the same link frame.
- Left and right legs come out with identical link masses.
- The URDF's 18 joints are identical to the approved ones, all 19 inertias are physical, and every mesh file exists.
- The toe is unchanged: forward kinematics reproduce the recorded neutral feet, and the tibia's lowest point is the same.
- The camera and lidar mount study gives the same results on the new geometry. The deck is 3 mm higher at the
  battery straps and the belly 2 mm lower.

## With the sensor head

`out/hexapod_mkii_step_20261122_with_sensor_head.urdf` is the same robot carrying the sensor head from
`../sensor_head/`. `add_sensor_head.py` puts seven parts in the body link with their CAD meshes: the plate, the Livox
Mid-360, the Orbbec Gemini 336, the screws, both cables and the lidar plug. The 18 moving joints and the 18 leg links
are identical to the candidate's. Two massless links on fixed joints mark the sensor frames.

![The URDF with the sensor head, drawn from its meshes](out/with_sensor_head_preview.png)

| Part | Mass | Basis |
|---|---:|---|
| Plate | 144.2 g | 5052 aluminium, mesh volume |
| Livox Mid-360 | 265.0 g | Livox's figure, spread evenly over the CAD volume |
| Orbbec Gemini 336 | 99.0 g | Orbbec's figure, spread evenly over the CAD volume |
| Mid-360 cable and plug | 98.7 g | assumed 1.5 g/cm³, mesh volume |
| Gemini 336 cable | 30.5 g | assumed 1.5 g/cm³, mesh volume |
| Screws | 4.2 g | 18-8 stainless, mesh volume |
| **Sensor head** | **641.6 g** | |

The robot goes from 8.106 kg to 8.748 kg and the body link from 2.490 kg to 3.132 kg. In the walking stance the
robot's centre of mass moves from 7.8 mm behind the body centre to 0.8 mm ahead of it, and rises 3.4 mm.

| Frame link | Origin in the body frame | Axes |
|---|---|---|
| `mid360` | (0, 120.0, 111.7) mm: the lidar's optical origin | parallel to the body frame |
| `gemini_336` | (0, 200.0, 76.7) mm: the centre of the camera's front window | +Y is the view direction, 25° below level; +X parallel to body +X |

- The plate, the lidar and the camera carry collision meshes. The screws and cables are visual only.
- Checked: the body inertia is physical; the Mid-360's underside is 47.0 mm below its frame and the camera's window
  is at its frame, as in the sensor head design; the studies' model reader loads the file.
- The candidate without the head stays as it was. The sensor studies and `../sensor_head/check_head.py` take it as
  their input and add the head themselves.

## How each part got its link and mass

- **Link.** 768 parts coincide with an approved part and inherit its link. The rest follow rules: body
  sub-assemblies belong to the body, each motor's output side belongs to the next link, an idler insert turns with
  the output, a connector goes with the nearest motor housing, and a leftover screw takes the link of the part whose
  surface is nearest.
- **Mass.** Volume from the STEP geometry times the density in `materials.json`. Each motor is then brought to
  191 g with a solid cylinder at its housing, as in the approved model. The correction is 128.5 to 128.7 g per motor.

## Limits

- Wiring harness, power board, lidar, cameras and GNSS are not in the CAD, so they are not in the candidate's mass.
  The URDF with the sensor head adds the lidar, the depth camera and their two cables only.
- The Jetson is drawn as a box. Its mass is spread over its real bodies.
- Meshes are one per part, in millimetres with a 0.001 scale, as visual and collision. There is no simplified
  collision set and no USD, and none of the repository's admission checks have been run.
- `FIRST JOINT TOP` is mounted flipped compared with the approved export. It was not used to locate any frame.

## Files

- `out/hexapod_mkii_step_20261122_candidate.urdf`, with `out/meshes/` (83 STL files, 16 MB)
- `out/hexapod_mkii_step_20261122_with_sensor_head.urdf` and `.json` hold the candidate with the sensor head and
  the record of each added part and frame. The URDF uses boxes for the lidar and camera and five meshes under
  `out/meshes/` for the other head parts. The CAD build regenerates the lidar and camera render meshes locally.
- `out/model.json`: every part with its link, mass, density and the basis for each
- `out/build_log.txt`: the full build report
- `materials.json`: densities to edit

## Re-run

Needs Python 3.11 with `numpy` and `cadquery-ocp`, and a checkout of the approved `robot/` folder. The last step,
`add_sensor_head.py`, needs `numpy` only.

```bash
python step_inventory.py "HEXAPOD MKII ASSY.step" inventory.json out/meshes
python build_urdf.py <path>/robot/hexapod_mkii_updated_v1 inventory.json materials.json out ../sensor_mount_study
python check_candidate.py out/hexapod_mkii_step_20261122_candidate.urdf <path>/robot/hexapod_mkii_updated_v1 ../sensor_mount_study
python add_sensor_head.py out/hexapod_mkii_step_20261122_candidate.urdf ../sensor_head/out out/hexapod_mkii_step_20261122_with_sensor_head.urdf
```
