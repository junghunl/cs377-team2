"""Gate g in [0, 1]: scales every teacher loss path.

    constant : g = 1, never switched off
    adaptive : every check_every steps the greedy returns of student and teacher are compared (check_episodes each,
               not counted in the budget); a pass (student > teacher; strict=False: >=) multiplies g by kappa,
               n_off passes in a row switch the teacher off for good (no more refits); a failed check resets the
               count. check_every accepts a float in (0, 1] = fraction of the budget.
"""


def steps(x, total):
    return int(round(x * total)) if isinstance(x, float) and 0 < x <= 1 else int(x)


class Constant:
    needs_comparison = False

    def __init__(self, total_steps):
        self.g, self.off_step = 1.0, None

    def update(self, t):
        return self.g

    @property
    def off(self):
        return False


class Adaptive:
    needs_comparison = True

    def __init__(self, total_steps, kappa=0.5, check_every=0.05, check_episodes=5, n_off=3, strict=True):
        self.kappa, self.n_off, self.check_episodes, self.strict = kappa, n_off, check_episodes, strict
        self.check_every = max(1, steps(check_every, total_steps))
        self.g, self.passes, self.off_step = 1.0, 0, None

    def update(self, t):
        if self.off_step is None and self.g == 0:
            self.off_step = t
        return self.g

    def compare(self, r_student, r_teacher):
        if r_student > r_teacher or (not self.strict and r_student == r_teacher):
            self.g *= self.kappa
            self.passes += 1
            if self.passes >= self.n_off:
                self.g = 0.0
        else:
            self.passes = 0

    @property
    def off(self):
        return self.off_step is not None


GATES = {"constant": Constant, "adaptive": Adaptive}
