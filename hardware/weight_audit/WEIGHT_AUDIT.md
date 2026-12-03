# Weight audit of the approved hexapod model

Audited on 22 November 2026: `hexapod_mkii_updated_v1`, mass-corrected URDF, 7.466 kg, 1,753 part instances.
Each part's mass was compared with its mesh volume to get the density the model implies, then checked against the
materials in the 16 October 2026 BOM review.

## The motor

The motor is the **RobStride 05 (RS05)**: a 48 V quasi-direct-drive actuator with a 7.75:1 reduction, 5.5 N·m peak
torque and two magnetic encoders.

- The BOM review names it "RobStride 05 QDD motor".
- Its CAD bodies carry the export name `FL46BLW10-48V-5N.m-DE`, which matches no public catalogue and appears to be
  the maker's internal designation.
- In the CAD the housing is Ø46 × 35.1 mm and the output flange Ø37 × 14 mm, consistent with the 46 × 46 × 44 mm
  that resellers list for the RS05.
- Published mass: 191 g ± 3 g in the RS05 manual, 191 g ± 10 g on the product page.
- It is not the RobStride EduLite 05, which a reseller lists at 242 g with a 9:1 reduction.

In the model each motor is 62.2 g of CAD bodies plus a 128.8 g correction, 191.0 g in all. The CAD bodies are all
set to aluminium 5052, including the bearing, which is why the correction exists. The 18 motors total 3.438 kg, 46%
of the model.

## Where the 7.466 kg is

| Group | Parts | Mass / kg | Implied density / kg·m⁻³ | Matches the BOM material |
|---|---:|---:|---:|---|
| Motors, 18 × 191 g | 666 | 3.438 | set by the correction | published nominal |
| Top and bottom enclosure | 2 | 0.814 | 2810 | yes, aluminium 7075 |
| Aluminium plates, flanges and holders | 85 | 1.792 | 2680 to 2703 | yes, aluminium 5052 and generic |
| Tibias, 6 × 85.1 g | 6 | 0.511 | 1181 | nylon, modelled solid |
| Coxa spacers, 6 × 29.6 g | 6 | 0.178 | 1300 | PETG, modelled solid |
| Fasteners | 646 | 0.595 | 7750 to 8040 | yes, steel and stainless |
| 6803 bearings, 18 | 342 | 0.138 | 7860 | yes, steel |
| **Total** | **1,753** | **7.466** | | |

## What is wrong or uncertain

1. **Everything electrical is missing.** The model has no battery, battery holder, Jetson, power board, wiring or
   sensors. The Onshape assembly has had a "LiPo 13S 2000" pack since at least October. A 13S 2 Ah pack stores about
   96 Wh, which at typical pack densities is roughly 0.5 to 0.65 kg. That figure is an estimate, not a measurement.
2. **Printed parts are modelled solid.** The tibias and spacers carry full material density. If they are printed
   with infill they are lighter, and the tibia is 70% of its link's mass, so leg inertia shifts with it.
3. **Motor mass is the published nominal.** The tolerance is ±3 to ±10 g per motor, ±54 to ±180 g over 18. Cables
   and connectors are not in the figure. The whole correction sits on the housing side as a solid cylinder, and
   rotor inertia is not modelled.
4. **The top enclosure is aluminium in the model.** Its volume is 143.9 cm³ and it weighs 404 g. Printed solid in
   PETG it would weigh about 183 g, 221 g less, and less again with infill.

The aluminium parts, fasteners and bearings are consistent with their stated materials.

## To settle it

Weigh one RS05 with its cable, one printed tibia, one coxa spacer, the battery and the new top plate. With those
five numbers the URDF masses can be corrected directly.

`weight_audit.py` reproduces the table from the model's own part records and meshes.
