# Shared contracts

You import `VelocityCommand` and `CommandEnvelope` from `contracts.command`,
and `Pose2D` from `contracts.pose`. Supply the permitted envelope when validating
a command. Commands, poses and sensor data that cross module boundaries use the
robot-front frame of `contracts.frames`: forward is body +Y, the sensor end, and
left is body -X. `body_to_navigation` keeps the legacy policy frame, forward
body -Y and left body +X, in which `c48_long` trained. `swap_vector`,
`swap_heading` and `swap_joints` convert between the two frames. These modules
use the standard library.

`command.CommandSet` builds the finite bank from the `commands` mapping in
`configs/walking_requirements.json`. Navigation, training and evaluation share
that builder. `load_requirement_set` reads one named set and its byte hash;
the default path selects `source/configs` in a frozen pack or the repository's
`configs`. Call it before the control loop. An envelope filters the bank and
does not create commands between its entries.

`release.COMPATIBILITY_KEYS` names the identity fields that the current PPO
loader checks. `release.runtime_changes` compares the complete runtime manifest
for both the loader and the site's native-approval status. These checks supply
no new deployment schema or hardware qualification.
Historical observation layouts and motor adapters remain in the archive.
