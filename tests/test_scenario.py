from pathlib import Path

import numpy as np
import pytest

from overtake.agents import PlannerAgent, RacingLineAgent
from overtake.planners import FollowPlanner, SigmoidPlanner
from overtake.prediction import ConstantVelocity
from overtake.scenario import apply_overrides, build_scenario, load_config
from overtake.vehicles import KinematicBicycle, PointMass

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def test_overrides_parse_values_and_create_levels():
    config = apply_overrides({"cars": {}}, ["cars.ego.ratios.a_x_max=1.2", "model=bicycle", "sim.dt=0.1"])
    assert config["cars"]["ego"]["ratios"]["a_x_max"] == pytest.approx(1.2)
    assert config["model"] == "bicycle"
    assert config["sim"]["dt"] == pytest.approx(0.1)
    with pytest.raises(ValueError):
        apply_overrides({}, ["no_equal_sign"])


def test_base_config_is_inherited():
    s0, s2 = load_config(CONFIGS / "s0_identical.yaml"), load_config(CONFIGS / "s2_braking.yaml")
    assert s2["cars"]["ego"]["ratios"] == {"a_x_max": 1.15}
    assert s2["cars"]["ego"]["agent"] == s0["cars"]["ego"]["agent"]      # unchanged parts come from S0
    assert s2["track"] == s0["track"]
    s5 = load_config(CONFIGS / "s5_prediction.yaml")                       # chain S5 -> S2 -> S0
    assert s5["cars"]["ego"]["agent"]["predictor"] == "constant_velocity"
    assert s5["cars"]["ego"]["ratios"] == {"a_x_max": 1.15}


@pytest.mark.parametrize("name", ["s0_identical", "s1_grip", "s2_braking", "s3_power", "s4_speed", "s5_prediction"])
def test_every_config_builds(name):
    sc = build_scenario(CONFIGS / f"{name}.yaml")
    assert set(sc.cars) == {"opponent", "ego"}
    assert isinstance(sc.cars["opponent"].agent, RacingLineAgent)
    assert isinstance(sc.cars["ego"].agent, PlannerAgent)


def test_components_follow_the_config():
    sc = build_scenario(CONFIGS / "s5_prediction.yaml", ["model=bicycle"])
    ego = sc.cars["ego"]
    assert isinstance(ego.model, KinematicBicycle)
    assert isinstance(ego.agent.planner, SigmoidPlanner)
    assert isinstance(ego.agent.predictor, ConstantVelocity)
    assert ego.params.a_x_max == pytest.approx(1.15 * sc.cars["opponent"].params.a_x_max)
    sc = build_scenario(CONFIGS / "s0_identical.yaml", ["cars.ego.agent.planner=follow"])
    assert isinstance(sc.cars["ego"].agent.planner, FollowPlanner)
    assert isinstance(sc.cars["ego"].model, PointMass)


def test_start_positions_gap_and_speed():
    sc = build_scenario(CONFIGS / "s0_identical.yaml", ["cars.ego.start.gap=10", "cars.ego.start.dv0=3"])
    opp, ego = sc.cars["opponent"], sc.cars["ego"]
    s_opp, _ = sc.track.to_frenet(opp.initial_state.x, opp.initial_state.y)
    s_ego, _ = sc.track.to_frenet(ego.initial_state.x, ego.initial_state.y)
    assert s_opp == pytest.approx(80.0, abs=0.05)
    assert s_opp - s_ego - opp.params.length == pytest.approx(10.0, abs=0.05)   # bumper-to-bumper gap
    v_line = np.interp(s_ego, ego.global_plan.s, ego.global_plan.trajectory.v)
    assert ego.initial_state.v == pytest.approx(v_line + 3.0, abs=0.05)         # line speed + dv0
    sc = build_scenario(CONFIGS / "s0_identical.yaml", ["cars.ego.start={behind: opponent, tau0: 0.2}"])
    s_ego2, _ = sc.track.to_frenet(sc.cars["ego"].initial_state.x, sc.cars["ego"].initial_state.y)
    gap = s_opp - s_ego2 - opp.params.length
    assert gap == pytest.approx(0.2 * sc.cars["opponent"].initial_state.v, abs=0.05)


def test_s0_follower_stays_behind_without_collision():
    """ T15: identical cars -> the planner refuses to overtake, no collision, ego finishes behind. """
    sc = build_scenario(CONFIGS / "s0_identical.yaml")
    result = sc.run()
    o = sc.outcome(result)
    assert not o.collision and not o.off_track and not o.overtook and not o.success
    assert o.margin < 0
    assert all(d.kind == "follow" for _, d in sc.cars["ego"].agent.decisions)


def test_clear_advantage_gives_a_successful_overtake():
    """ A much slower opponent on a long exit: the planner overtakes safely. """
    sc = build_scenario(CONFIGS / "s0_identical.yaml", ["cars.opponent.scale=0.6", "track.l_out=300",
                                                         "cars.opponent.start.s=40", "v0=40"])
    o = sc.outcome(sc.run())
    assert o.success and o.overtook and o.safe_reentry and not o.collision
