from __future__ import annotations
from typing import Iterable, Optional, Sequence, Tuple, Union
from pathlib import Path
import numpy as np
import gymnasium as gym
from gymnasium import spaces

from ..scenario import build_scenario
from ..sim import start_state
from .rewards import STRATEGIES, RewardWeights, step_reward, strategy_violation, terminal_reward

N_OBS = 16


class OvertakeEnv(gym.Env):
    """
    Args:
        config:     YAML path or dict.
        controlled: name of the car driven by the policy.
        strategy:   "inside", "outside", "exit" or None (defender / free).
        model:      vehicle model of the controlled car ("bicycle" for Phase 2), None = config.
        role:       "attacker" (starts behind the other car) or "defender" (starts ahead).
        gap_range:  range of the initial time gap tau0 between the cars [s].
        dv0_range:  range of the initial speed offset of the controlled car vs its line [m/s].
        reward:     RewardWeights.
        lookahead:  distances of the curvature samples ahead [m].
        tau_min:    finishing margin needed for a win [s].
        overrides:  extra "key.path=value" config overrides.
    """

    metadata = {"render_modes": []}

    def __init__(self, config: Union[str, Path, dict] = "configs/s0_identical.yaml", controlled: str = "ego",
                 strategy: Optional[str] = "inside", model: Optional[str] = "bicycle", role: str = "attacker",
                 gap_range: Tuple[float, float] = (0.05, 0.4), dv0_range: Tuple[float, float] = (0.0, 0.0),
                 reward: Optional[RewardWeights] = None, lookahead: Sequence[float] = (10.0, 30.0, 60.0),
                 tau_min: float = 0.1, overrides: Optional[Iterable[str]] = None):
        if strategy is not None and strategy not in STRATEGIES:
            raise ValueError(f"Unknown strategy '{strategy}'. Known: {STRATEGIES} or None.")
        if role not in ("attacker", "defender"):
            raise ValueError("role must be 'attacker' or 'defender'.")
        extra = [f"cars.{controlled}.agent={{type: external}}"]
        if model is not None:
            extra.append(f"cars.{controlled}.model={model}")
        self.scenario = build_scenario(config, list(overrides or []) + extra)
        self.sim, self.track = self.scenario.simulator, self.scenario.track
        if controlled not in self.scenario.cars or len(self.scenario.cars) != 2:
            raise ValueError(f"The config needs exactly two cars, one of them named '{controlled}'.")
        self.me = self.scenario.cars[controlled]
        self.other = next(c for name, c in self.scenario.cars.items() if name != controlled)
        self.strategy, self.role = strategy, role
        self.gap_range, self.dv0_range, self.tau_min = gap_range, dv0_range, tau_min
        self.w = reward or RewardWeights()
        self.lookahead = np.asarray(lookahead, dtype=float)
        self._other_start = self.other.initial_state
        self._s_other0 = float(self.track.to_frenet(self._other_start.x, self._other_start.y)[0])

        self.low, self.high = self.me.model.action_bounds()
        self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        self.observation_space = spaces.Box(-5.0, 5.0, shape=(N_OBS,), dtype=np.float32)

    # ------------------------------------ Gymnasium API ---------------------------------------
    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        options = options or {}
        tau0 = float(options.get("tau0", self.np_random.uniform(*self.gap_range)))
        dv0 = float(options.get("dv0", self.np_random.uniform(*self.dv0_range)))
        self._place(tau0, dv0)
        self.sim.reset()
        self._prev = self._frenet()
        self.episode_terms = {}
        return self._observation(), {"tau0": tau0, "dv0": dv0}

    def step(self, action):
        a = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        self.sim.step({self.me.name: self.scale_action(a)})

        s_me, s_o = self.me.s, self.other.s
        ds_me = s_me - self._prev[0]
        ds_gap = (s_me - s_o) - (self._prev[0] - self._prev[1])
        violation = strategy_violation(self.strategy, s_me, self.me.d, s_o, self.other.d, self.track,
                                       self.me.params.length, self.w.zone_before)
        terms = step_reward(self.w, ds_me, ds_gap, violation)
        self._prev = self._frenet()

        collision = self.sim.collision
        off_track = self.me.name in self.sim.off_track
        finished = self.me.finish_time is not None
        terminated = collision or off_track or finished
        truncated = (not terminated) and self.sim.t >= self.sim.t_max - 1e-9
        won = finished and not collision and self._won()
        if terminated:
            terms.update(terminal_reward(self.w, won, collision, off_track))
        for key, value in terms.items():
            self.episode_terms[key] = self.episode_terms.get(key, 0.0) + value

        info = {"violation": violation, "terms": terms}
        if terminated or truncated:
            info.update(episode_terms=dict(self.episode_terms), won=won, collision=collision,
                        off_track=off_track, t=self.sim.t)
        return self._observation(), float(sum(terms.values())), terminated, truncated, info

    # ------------------------------------ Helpers ---------------------------------------
    def scale_action(self, a: np.ndarray) -> np.ndarray:
        """ [-1, 1]^2 -> the model's action bounds (-1 = lower bound, +1 = upper bound). """
        return self.low + 0.5 * (a + 1.0) * (self.high - self.low)

    def _place(self, tau0: float, dv0: float) -> None:
        """ Controlled car tau0 seconds behind (attacker) or ahead of (defender) the other car. """
        gap = tau0 * self._other_start.v + 0.5 * (self.me.params.length + self.other.params.length)
        s = self._s_other0 - gap if self.role == "attacker" else self._s_other0 + gap
        plan = self.me.global_plan
        v = float(np.interp(s, plan.s, plan.trajectory.v)) + dv0
        self.me.initial_state = start_state(self.track, s, plan.d_at(s), v)

    def _frenet(self):
        return (self.me.s, self.other.s)

    def _won(self) -> bool:
        t_me, t_o = self.me.finish_time, self.other.finish_time
        if t_o is None:                                   # the other car has not finished yet
            return True
        return t_o - t_me >= self.tau_min

    def _observation(self) -> np.ndarray:
        me, o, track = self.me, self.other, self.track
        st, plan = me.state, me.global_plan
        half = track.width / 2.0
        _, _, psi_track, _ = track.at_s(me.s)
        heading_error = (st.psi - psi_track + np.pi) % (2 * np.pi) - np.pi
        kappa_ahead = np.asarray(track.at_s(np.minimum(me.s + self.lookahead, track.length))[3]) * track.radius
        onehot = np.zeros(3)
        if self.strategy is not None:
            onehot[STRATEGIES.index(self.strategy)] = 1.0
        obs = np.concatenate([
            [st.v / me.params.v_max,
             (st.v - np.interp(me.s, plan.s, plan.trajectory.v)) / 10.0,
             heading_error / 0.5,
             me.d / half,
             (me.d - plan.d_at(me.s)) / half],
            kappa_ahead,
            [(track.corner_start - me.s) / 100.0,
             (track.corner_end - me.s) / 100.0,
             (o.s - me.s) / 50.0,
             (o.d - me.d) / half,
             (o.state.v - st.v) / 10.0],
            onehot,
        ])
        return np.clip(obs, -5.0, 5.0).astype(np.float32)
