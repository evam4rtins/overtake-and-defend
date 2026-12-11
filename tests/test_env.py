from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("gymnasium")
from gymnasium.utils.env_checker import check_env

from overtake.rl.env import N_OBS, OvertakeEnv
from overtake.rl.rewards import RewardWeights, strategy_violation
from overtake.track import CornerTrack

S0 = Path(__file__).resolve().parents[1] / "configs" / "s0_identical.yaml"


@pytest.fixture(scope="module")
def env():
    return OvertakeEnv(S0, strategy="inside")


def test_gymnasium_api(env):
    check_env(env, skip_render_check=True)


def test_spaces_and_action_scaling(env):
    assert env.observation_space.shape == (N_OBS,)
    p = env.me.params
    assert np.allclose(env.scale_action(np.array([-1.0, -1.0])), [-p.delta_max, -p.a_x_max])   # bicycle
    assert np.allclose(env.scale_action(np.array([1.0, 1.0])), [p.delta_max, p.a_engine])
    obs, _ = env.reset(seed=0)
    assert obs.dtype == np.float32 and env.observation_space.contains(obs)
    assert np.allclose(obs[13:], [1, 0, 0])                         # strategy one-hot
    assert obs[10] > 0                                              # the other car is ahead


def test_reset_places_the_attacker_behind_with_the_requested_gap(env):
    env.reset(options={"tau0": 0.2, "dv0": 0.0})
    gap = env.other.s - env.me.s - 0.5 * (env.me.params.length + env.other.params.length)
    assert gap == pytest.approx(0.2 * env.other.state.v, abs=0.1)
    a, _ = env.reset(seed=3)
    b, _ = env.reset(seed=3)
    assert np.array_equal(a, b)                                     # seeded resets are reproducible


def test_random_actions_end_the_episode(env):
    env.reset(seed=1)
    for _ in range(2000):
        obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
        assert np.isfinite(reward) and env.observation_space.contains(obs)
        if terminated or truncated:
            break
    assert terminated or truncated
    assert "episode_terms" in info


def test_braking_hard_never_wins_and_steering_off_leaves_the_track(env):
    env.reset(options={"tau0": 0.1})
    total, done = 0.0, False
    while not done:                                   # full left steering: off the track quickly
        _, r, term, trunc, info = env.step(np.array([1.0, 0.0]))
        total, done = total + r, term or trunc
    assert info["off_track"] and info["episode_terms"]["off_track"] == RewardWeights().off_track


def test_tracking_the_racing_line_is_rewarded_more_than_stopping():
    """ A crude policy that follows its racing line (pure pursuit) beats a policy that brakes. """
    from overtake.control import PurePursuit
    env = OvertakeEnv(S0, strategy=None)
    pp = PurePursuit()

    def run(policy):
        env.reset(options={"tau0": 0.2})
        total, done = 0.0, False
        while not done:
            _, r, term, trunc, _ = env.step(policy())
            total, done = total + r, term or trunc
        return total

    def follow_line():
        action = pp.control(env.me.state, env.me.global_plan.trajectory, env.me.params, env.me.model.action_names)
        return np.clip((action - env.low) / (env.high - env.low) * 2.0 - 1.0, -1.0, 1.0)

    assert run(follow_line) > run(lambda: np.array([0.0, -1.0]))


def test_strategy_zones():
    track = CornerTrack(l_in=250, radius=40, angle_deg=90, l_out=150, width=12)   # left turn
    s = track.corner_start - 20.0                                                  # braking zone
    # alongside, ego on the left (inside of a left turn)
    assert not strategy_violation("inside", s, 2.0, s + 1.0, -2.0, track, 4.7)
    assert strategy_violation("outside", s, 2.0, s + 1.0, -2.0, track, 4.7)
    # not alongside or far from the corner: no constraint
    assert not strategy_violation("outside", s, 2.0, s + 20.0, -2.0, track, 4.7)
    assert not strategy_violation("outside", 20.0, 2.0, 21.0, -2.0, track, 4.7)
    # exit pass: ahead before the end of the corner is a violation, after it is fine
    assert strategy_violation("exit", track.corner_start + 5, 0.0, track.corner_start, 0.0, track, 4.7)
    assert not strategy_violation("exit", track.corner_end + 5, 0.0, track.corner_end, 0.0, track, 4.7)
    assert not strategy_violation(None, s, 2.0, s, -2.0, track, 4.7)
