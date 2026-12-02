"""DAgger distillation: a student with the actor's own inputs and outputs learns to act as "frozen
delay predictor in front of a frozen teacher actor" does, with no predictor.

This is the method of records/distilled_bm0_u1000_20261112/scripts/distill_train.py (which wraps
the surrogate trainer) as an object the native trainer installs (scripts/train.py ``--distill``):
the teacher is a frozen copy of the loaded actor, the student starts as that actor, and only the
algorithm's ``act`` and ``update`` are replaced.

- Rollouts: the student acts (its sampled action). For a fraction BETA of the robots, re-chosen each
  update, the teacher acts instead (its mean plus a deviation of the student's size), so early
  rollouts reach the states the teacher reaches; BETA falls linearly from ``beta0`` to 0 over
  ``beta_updates`` updates, after which the student drives alone.
- Labels: on every stored state, the teacher's deterministic action with the predictor ``controls``
  controls ahead in front of the teacher's first layer.
- Update: ``epochs`` passes of mean-squared error between the student's deterministic action and the
  label in six mini-batches, Adam at ``lr`` over the student actor's MLP only. The critic is fitted
  to the rollout's returns with its own Adam (1e-4), so it stays usable for a later PPO stage. PPO's
  loss and optimizer are not used. No anchor.

The random streams are the surrogate script's (CPU generators seeded seed + 7919 and, for the first
rollout's teacher rows, seed + 104729); the draws move to the learner's device.
"""

import copy

import torch

OPTIONS = {"beta0": 0.5, "beta_updates": 200, "epochs": 5, "lr": 5e-4}


class Distillation:
    """Replace ``algorithm.act`` and ``algorithm.update`` with DAgger against a frozen teacher."""

    def __init__(self, algorithm, predictor, controls, seed, **options):
        unknown = set(options) - set(OPTIONS)
        if unknown:
            raise ValueError("Unknown distillation options: " + ", ".join(sorted(unknown)))
        self.options = {**OPTIONS, **options}
        self.algorithm, self.controls = algorithm, int(controls)
        self.predictor = predictor.eval()
        for parameter in self.predictor.parameters():
            parameter.requires_grad_(False)
        self.predictor_before = {k: v.clone() for k, v in self.predictor.state_dict().items()}
        teacher = copy.deepcopy(algorithm.actor).eval()
        for parameter in teacher.parameters():
            parameter.requires_grad_(False)
        self.teacher_before = {k: v.clone() for k, v in teacher.state_dict().items()}
        teacher.mlp.register_forward_pre_hook(self.ahead)
        self.teacher = teacher
        self.student = algorithm.actor
        self.actor_optimizer = torch.optim.Adam(
            self.student.mlp.parameters(), lr=self.options["lr"]
        )
        self.critic_optimizer = torch.optim.Adam(algorithm.critic.parameters(), lr=1e-4)
        self.generator = torch.Generator().manual_seed(int(seed) + 7919)
        self.first_generator = torch.Generator().manual_seed(int(seed) + 104729)
        self.update_count = 0
        self.mask = None
        self.log = []
        self.stock_act = algorithm.act
        algorithm.act = self.act
        algorithm.update = self.update

    def ahead(self, module, inputs):
        x = inputs[0]
        with torch.no_grad():
            predicted = self.predictor(x.reshape(-1, x.shape[-1]), controls=self.controls)
        return (predicted.reshape(x.shape),) + tuple(inputs[1:])

    def beta(self):
        if self.options["beta_updates"] <= 0:
            return 0.0
        return max(
            0.0, self.options["beta0"] * (1 - self.update_count / self.options["beta_updates"])
        )

    def act(self, obs):
        if self.update_count == 0 and self.mask is None and self.beta() > 0:
            # The first rollout's teacher rows: the storage is sized only once the runner acts.
            self.mask = torch.rand(obs.batch_size[0], generator=self.first_generator) < self.beta()
        actions = self.stock_act(obs)
        if self.mask is not None and bool(self.mask.any()):
            with torch.no_grad():
                label = self.teacher(obs)
                noise = torch.randn(label.shape, generator=self.generator).to(label.device)
                driven = (label + noise * self.student.output_std).to(actions.dtype)
                mask = self.mask.to(actions.device)
                actions = actions.clone()
                actions[mask] = driven[mask]
            self.algorithm.transition.actions = actions.detach()
        return actions

    def update(self):
        algorithm = self.algorithm
        storage = algorithm.storage
        observations = storage.observations.flatten(0, 1)
        returns = storage.returns.flatten(0, 1)
        rows = returns.shape[0]
        with torch.no_grad():
            labels = self.teacher(observations)
            before = (self.student(observations) - labels).pow(2).mean().item()
        batches = 6
        actor_loss = critic_loss = 0.0
        for _ in range(self.options["epochs"]):
            order = torch.randperm(rows, generator=self.generator).to(returns.device)
            for chunk in order.chunk(batches):
                batch = observations[chunk]
                loss = (self.student(batch) - labels[chunk]).pow(2).mean()
                self.actor_optimizer.zero_grad()
                loss.backward()
                self.actor_optimizer.step()
                actor_loss += loss.item()
                value = algorithm.critic(batch).squeeze(-1)
                value_loss = (value - returns[chunk].squeeze(-1)).pow(2).mean()
                self.critic_optimizer.zero_grad()
                value_loss.backward()
                self.critic_optimizer.step()
                critic_loss += value_loss.item()
        steps = self.options["epochs"] * batches
        with torch.no_grad():
            after = (self.student(observations) - labels).pow(2).mean().item()
        self.log.append(
            {
                "update": self.update_count,
                "beta": round(self.beta(), 4),
                "teacher_driven_robots": 0 if self.mask is None else int(self.mask.sum()),
                "mse_before": before,
                "mse_after": after,
                "label_abs_mean": labels.abs().mean().item(),
            }
        )
        print(
            f"DISTILL update {self.update_count} beta {self.beta():.3f} "
            f"mse {before:.5f} -> {after:.5f}",
            flush=True,
        )
        storage.clear()
        self.update_count += 1
        count = storage.observations.shape[1]
        beta = self.beta()
        self.mask = (torch.rand(count, generator=self.generator) < beta) if beta > 0 else None
        return {"value": critic_loss / steps, "surrogate": actor_loss / steps, "entropy": 0.0}

    def record(self):
        """What the run distilled, for ``distillation.json``; raises when a frozen weight moved."""
        teacher_unchanged = all(
            torch.equal(self.teacher_before[k], v) for k, v in self.teacher.state_dict().items()
        )
        predictor_unchanged = all(
            torch.equal(self.predictor_before[k], v) for k, v in self.predictor.state_dict().items()
        )
        if not (teacher_unchanged and predictor_unchanged):
            raise RuntimeError("A frozen teacher or predictor weight moved during distillation")
        return {
            "label": "DAgger distillation of teacher + delay predictor into a student without one",
            "controls_ahead": self.controls,
            "options": dict(self.options),
            "teacher_weights_unchanged": teacher_unchanged,
            "predictor_weights_unchanged": predictor_unchanged,
            "updates": self.log,
        }
