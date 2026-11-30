"""Draw the leg-stand fitted dynamics per episode on the native simulator.

Opt-in. ``IsaacEnv`` receives no ``randomization`` by default, and then takes no branch of this
module: the canonical run reads, writes and declares what it did before. With one, each reset
draws the selected rows' damping scale, toe friction scale, joint friction, rotor inertia and
action delay with ``locomotion.dynamics.draw`` (the surrogate's draw: the same seed tuple and order,
so a row's episode gets the same values in both simulators, except that the toe friction is written
at the nearest of ``FRICTION_LEVELS`` levels of its range) and writes them to the motor and to PhysX.

The ranges are a ``locomotion.dynamics.DynamicsRandomization`` limited to its five fitted fields:
the surrogate's mass, motor-strength and sag fields have no native counterpart here and must keep
their canonical values.

The scene checks keep their canonical expectations. ``verify_scene`` runs before the first reset,
so it reads the canonical scene; ``NativeRandomizer.restore`` writes the canonical values back
before the final recipe check and records what the run drew. The first application and the
restore read every written value back from the simulator and raise when one differs from its
draw, so a write PhysX did not take stops the run.
"""

from dataclasses import fields

from locomotion.dynamics import (
    DRAW_TAG,
    JOINT_TYPES,
    DynamicsRandomization,
    draw,
    randomization_overrides,
)

SCHEMA = "hexapod_native_dynamics_randomization_v1"
NATIVE_FIELDS = (
    "friction_scale",
    "kd_scale",
    "action_delay_controls",
    "joint_friction_nm",
    "armature_kg_m2",
)
CANONICAL_MATERIAL = (1.0, 1.0, 0.0)  # static friction, dynamic friction, restitution
# PhysX keeps a material per distinct property triple and limits a scene to 64,000 of them, so a
# fresh friction value at every reset would exhaust it within a run (Isaac Lab's material
# randomization buckets its samples for the same reason). The written friction is the draw snapped
# to this many evenly spaced levels of its range.
FRICTION_LEVELS = 64


def native_randomization(items):
    """The ``DynamicsRandomization`` that ``FIELD=VALUE`` items declare; None without items.

    Only the five fitted fields are native; a field named twice or any other field is refused.
    """
    if not items:
        return None
    names = [item.partition("=")[0] for item in items]
    if len(set(names)) != len(names) or set(names) - set(NATIVE_FIELDS):
        raise ValueError(
            "A native randomization item is FIELD=VALUE, once per field, with FIELD one of "
            + ", ".join(NATIVE_FIELDS)
        )
    try:
        spec = randomization_overrides(items)
    except (SyntaxError, TypeError) as error:
        raise ValueError("A native randomization value is a Python literal") from error
    require_native(spec)
    return spec


def require_native(spec):
    """Refuse the surrogate-only fields at anything but their canonical values."""
    canonical = DynamicsRandomization()
    for field in fields(DynamicsRandomization):
        if field.name not in NATIVE_FIELDS and getattr(spec, field.name) != getattr(
            canonical, field.name
        ):
            raise ValueError(field.name + " has no native counterpart")


def active(spec, name):
    """Whether a field can draw a value other than the canonical one."""
    if name in ("friction_scale", "kd_scale"):
        return tuple(float(v) for v in getattr(spec, name)) != (1.0, 1.0)
    if name == "action_delay_controls":
        return spec.delay_range()[1] > 0
    return any(high > 0 for _, high in spec.joint_ranges(name))


def friction_level(spec, value):
    """The friction scale written for a draw: the nearest of FRICTION_LEVELS levels of the range."""
    low, high = (float(v) for v in spec.friction_scale)
    if high == low:
        return low
    step = (high - low) / (FRICTION_LEVELS - 1)
    return low + round((value - low) / step) * step


def declaration(spec):
    """The ranges as the run's identity records them."""
    return {
        "schema": SCHEMA,
        "stream": f"locomotion.dynamics.draw: numpy default_rng((seed, {DRAW_TAG}, row, episode))",
        "friction_scale": [float(v) for v in spec.friction_scale],
        "friction_levels": FRICTION_LEVELS,
        "kd_scale": [float(v) for v in spec.kd_scale],
        "action_delay_controls": list(spec.delay_range()),
        "joint_friction_nm": [list(pair) for pair in spec.joint_ranges("joint_friction_nm")],
        "armature_kg_m2": [list(pair) for pair in spec.joint_ranges("armature_kg_m2")],
        "joint_types": list(JOINT_TYPES),
    }


class NativeBody:
    """Write a declared body link (robots/body_mass.py) to every replica, and the canonical one back.

    ``body`` is ``body_declaration``'s record: the canonical link it was computed from and the new
    mass, centre of mass and inertia tensor (about the centre, body axes). Before writing, the
    simulator's canonical body is read and must equal the record's canonical link, with an identity
    centre-of-mass orientation, so the written tensor is in the frame PhysX reads it in; every write
    is read back.
    """

    def __init__(self, env, body):
        self.env, self.body = env, body
        self.index = env.native_body_names.index("body")
        self.canonical = None
        self.written = False

    def values(self, canonical=False):
        import torch

        key = "old_" if canonical else ""
        mass = torch.tensor(self.body[key + "mass_kg"], dtype=torch.float32)
        com = torch.tensor([*self.body[key + "com_m"], 0.0, 0.0, 0.0, 1.0], dtype=torch.float32)
        inertia = torch.tensor(self.body[key + "inertia"], dtype=torch.float32)
        return mass, com, inertia.reshape(9)

    def read(self):
        env, b = self.env, self.index
        return (
            env.get("get_masses")[:, b].cpu(),
            env.get("get_coms")[:, b].cpu(),
            env.get("get_inertias")[:, b].cpu(),
        )

    def check(self, canonical=False):
        """Raise unless every replica holds the body (or the canonical one); return the largest error."""
        import torch

        actual = self.read()
        want = self.values(canonical)
        errors = []
        for name, got, expected in zip(("mass", "com", "inertia"), actual, want):
            expected = expected.expand_as(got)
            if not torch.allclose(got, expected, rtol=1e-5, atol=1e-7):
                raise ValueError(
                    f"Native body {name} readback differs from the "
                    + ("canonical model" if canonical else "written body")
                )
            errors.append(float((got - expected).abs().max()))
        return max(errors)

    def write(self, canonical=False):
        import torch

        env, b = self.env, self.index
        rows = torch.arange(env.num_envs)
        masses, coms, inertias = (
            env.get(g).cpu() for g in ("get_masses", "get_coms", "get_inertias")
        )
        mass, com, inertia = self.values(canonical)
        masses[:, b], coms[:, b], inertias[:, b] = mass, com, inertia
        env.write_body(masses, coms, inertias, rows)

    def apply(self):
        """Check the canonical body, write the declared one and read it back; once per run."""
        if self.written:
            return None
        canonical = self.check(canonical=True)
        self.write()
        self.written = True
        return {
            "canonical_readback_max_error": canonical,
            "written_readback_max_error": self.check(),
        }

    def restore(self):
        before = self.check()
        self.write(canonical=True)
        return {
            "before_restore_readback_max_error": before,
            "restored_readback_max_error": self.check(canonical=True),
        }


class NativeRandomizer:
    """Hold each row's draw, write it at reset and delay the action; ``env`` is the IsaacEnv.

    ``body`` (optional) is a ``robots/body_mass.body_declaration`` record written to every replica
    at the first reset; ``spec`` may then be the canonical ``DynamicsRandomization()``.
    """

    def __init__(self, env, spec, body=None):
        import numpy as np
        import torch

        require_native(spec)
        self.env, self.spec = env, spec
        self.body = None if body is None else NativeBody(env, body)
        self.body_readback = None
        count = env.num_envs
        self.episode = np.zeros(count, dtype=np.int64)
        self.base_damping = env.motor.damping.clone()
        self.joint_type = torch.tensor(
            [JOINT_TYPES.index(name.split("_")[1]) for name in env.native_joint_names],
            device=env.device,
        )
        self.active = {name: active(spec, name) for name in NATIVE_FIELDS}
        # A row that drew delay d reads the action from d controls back, so the queue keeps the
        # largest delay plus the current control (surrogate/env.py).
        self.depth = spec.delay_range()[1] + 1
        queued = self.active["action_delay_controls"]
        self.queue = torch.zeros((count, self.depth, 18), device=env.device) if queued else None
        self.fill = torch.zeros(count, dtype=torch.long, device=env.device)
        self.steps = torch.zeros(count, dtype=torch.long, device=env.device)
        self.draws = {
            "friction_scale": np.ones(count),
            "kd_scale": np.ones(count),
            "action_delay_controls": np.zeros(count),
            **{f"joint_friction_{kind}_nm": np.zeros(count) for kind in JOINT_TYPES},
            **{f"armature_{kind}_kg_m2": np.zeros(count) for kind in JOINT_TYPES},
        }
        self.applications = 0
        self.first_readback = None
        self.restored = False

    def per_joint(self, key, rows=None):
        """A per-type draw as (rows, 18) values in the native joint order."""
        import torch

        table = torch.stack(
            [
                torch.as_tensor(self.draws[key.format(kind)], dtype=torch.float32)
                for kind in JOINT_TYPES
            ],
            dim=-1,
        ).to(self.env.device)
        if rows is not None:
            table = table[rows]
        return table[:, self.joint_type]

    def reset(self, rows):
        """Draw the selected rows' next episode and write it to the motor and to PhysX."""
        import torch

        if self.restored:
            raise RuntimeError("The canonical dynamics were restored; no further draw is written")
        env = self.env
        rows = rows.to(torch.long)
        if not len(rows):
            return
        if self.body is not None and not self.body.written:
            # The first reset follows verify_scene, which reads the canonical masses.
            self.body_readback = self.body.apply()
        for row in rows.tolist():
            d = draw(self.spec, env.config.seed, row, self.episode[row])
            self.episode[row] += 1
            self.draws["friction_scale"][row] = friction_level(self.spec, d.friction_scale)
            self.draws["kd_scale"][row] = d.kd_scale
            self.draws["action_delay_controls"][row] = d.action_delay_controls
            for kind, friction, armature in zip(JOINT_TYPES, d.joint_friction_nm, d.armature_kg_m2):
                self.draws[f"joint_friction_{kind}_nm"][row] = friction
                self.draws[f"armature_{kind}_kg_m2"][row] = armature
        self.write(rows)
        if self.queue is not None:
            self.queue[rows] = 0.0
            self.fill[rows] = 0
            self.steps[rows] = torch.as_tensor(
                self.draws["action_delay_controls"], dtype=torch.long, device=env.device
            )[rows]
        self.applications += 1
        if self.first_readback is None and len(rows) == env.num_envs:
            self.first_readback = self.verify()

    def scale(self, key, rows):
        import torch

        return torch.as_tensor(self.draws[key], dtype=torch.float32, device=self.env.device)[rows]

    def write(self, rows, canonical=False):
        """Write the rows' draws, or the canonical values, to the motor and the PhysX model."""
        import torch

        env = self.env
        ids = rows.to(torch.int32)
        if self.active["kd_scale"]:
            kd = (
                torch.ones(len(rows), device=env.device)
                if canonical
                else self.scale("kd_scale", rows)
            )
            env.motor.damping[rows] = self.base_damping[rows] * kd[:, None]
        if self.active["armature_kg_m2"]:
            armature = self.per_joint("armature_{}_kg_m2", rows)
            env.robot.write_joint_armature_to_sim_index(
                armature=torch.zeros_like(armature) if canonical else armature, env_ids=ids
            )
        if self.active["joint_friction_nm"]:
            friction = self.per_joint("joint_friction_{}_nm", rows)
            if canonical:
                friction = torch.zeros_like(friction)
            # Static and dynamic friction are efforts in Nm on this Isaac Sim (5 and later); with
            # both at the drawn value the joint resists with that torque, moving or at rest, as
            # MuJoCo's frictionloss does. No viscous term.
            env.robot.write_joint_friction_coefficient_to_sim_index(
                joint_friction_coeff=friction,
                joint_dynamic_friction_coeff=friction,
                joint_viscous_friction_coeff=torch.zeros_like(friction),
                env_ids=ids,
            )
        if self.active["friction_scale"]:
            # The floor and the robot share one material at 1.0 with the multiply combine mode, so
            # the robot shapes' friction is the contact's friction scale.
            materials = env.get("get_material_properties")
            value = (
                torch.ones(len(rows), device=materials.device)
                if canonical
                else self.scale("friction_scale", rows).to(materials.device)
            )
            materials[rows.to(materials.device), :, 0] = value[:, None]
            materials[rows.to(materials.device), :, 1] = value[:, None]
            env.write_materials(materials, rows)

    def delayed(self, action):
        """The action the servo sees under each row's drawn delay; a new episode starts undelayed."""
        import torch

        if self.queue is None:
            return action
        self.queue = torch.roll(self.queue, -1, dims=1)
        self.queue[:, -1] = action
        take = torch.minimum(self.steps, self.fill)
        self.fill = torch.clamp(self.fill + 1, max=self.depth)
        rows = torch.arange(len(self.steps), device=self.steps.device)
        return self.queue[rows, self.depth - 1 - take]

    def expected(self, canonical=False):
        """What the motor and PhysX must hold for every row: the draws, or the canonical values."""
        import torch

        env = self.env
        every = torch.arange(env.num_envs, device=env.device)
        values = {}
        if self.active["kd_scale"]:
            kd = (
                torch.ones(env.num_envs, device=env.device)
                if canonical
                else self.scale("kd_scale", every)
            )
            values["kd_scale"] = (env.motor.damping, self.base_damping * kd[:, None])
        if self.active["armature_kg_m2"]:
            armature = self.per_joint("armature_{}_kg_m2")
            values["armature_kg_m2"] = (
                env.get("get_dof_armatures"),
                torch.zeros_like(armature) if canonical else armature,
            )
        if self.active["joint_friction_nm"]:
            friction = self.per_joint("joint_friction_{}_nm")
            if canonical:
                friction = torch.zeros_like(friction)
            want = torch.stack((friction, friction, torch.zeros_like(friction)), dim=-1)
            values["joint_friction_nm"] = (env.get("get_dof_friction_properties"), want)
        if self.active["friction_scale"]:
            actual = env.get("get_material_properties")
            scale = (
                torch.ones(env.num_envs, device=actual.device)
                if canonical
                else self.scale("friction_scale", every).to(actual.device)
            )
            want = torch.as_tensor(CANONICAL_MATERIAL, dtype=actual.dtype, device=actual.device)
            want = want.expand_as(actual).clone()
            want[:, :, 0] = scale[:, None]
            want[:, :, 1] = scale[:, None]
            values["friction_scale"] = (actual, want)
        return values

    def verify(self, canonical=False):
        """Read every written value back; raise when one differs, else return each field's largest error."""
        import torch

        errors = {}
        for name, (actual, want) in self.expected(canonical).items():
            want = want.to(actual.device)
            if actual.shape != want.shape:
                raise ValueError(f"Native {name} readback has shape {tuple(actual.shape)}")
            if not torch.allclose(actual, want, rtol=1e-5, atol=1e-7):
                raise ValueError(f"Native {name} readback differs from the written value")
            errors[name] = float((actual - want).abs().max())
        return errors

    def restore(self):
        """Check the last draws are still in place, write the canonical values back and read them.

        Return the record of what the run drew, for the native readback file.
        """
        import torch

        env = self.env
        before = self.verify()
        self.write(torch.arange(env.num_envs, device=env.device), canonical=True)
        self.steps.zero_()
        self.restored = True
        body = None
        if self.body is not None:
            body = {
                **{k: v for k, v in self.body.body.items() if k != "parts"},
                "first_reset": self.body_readback,
                **self.body.restore(),
            }
        return {
            "body": body,
            "ranges": declaration(self.spec),
            "fields_written": sorted(name for name, on in self.active.items() if on),
            "reset_calls": self.applications,
            "episodes_drawn": int(self.episode.sum()),
            "last_draws": {key: value.tolist() for key, value in self.draws.items()},
            "first_reset_readback_max_error": self.first_readback,
            "before_restore_readback_max_error": before,
            "restored_readback_max_error": self.verify(canonical=True),
            "restored_before_final_recipe_check": True,
        }
