from __future__ import annotations
import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Union
import numpy as np
import yaml

from .agents import PlannerAgent, RacingLineAgent
from .planners import PLANNERS
from .prediction import PREDICTORS
from .racing_line import racing_line
from .sim import Car, EpisodeResult, Outcome, Simulator, outcome, start_state
from .track import CornerTrack
from .types import VehicleParams
from .vehicles import KinematicBicycle, PointMass

MODELS = {"point_mass": PointMass, "bicycle": KinematicBicycle}
AGENTS = {"racing_line": RacingLineAgent, "planner": PlannerAgent}

DEFAULTS: Dict[str, Any] = {
    "track": {"l_in": 250.0, "radius": 40.0, "angle_deg": 90.0, "l_out": 150.0, "width": 12.0},
    "v0": 50.0,                       # entry speed used to compute the racing lines [m/s]
    "model": "point_mass",            # default model of every car
    "sim": {"dt": 0.05, "t_max": 40.0},
    "outcome": {"ego": "ego", "opponent": "opponent", "tau_min": 0.1,
                "reentry_t_hw": 0.3, "reentry_offset": 2.0},
    "cars": {},
}

# ------------------------------------ Config handling ---------------------------------------
def load_config(source: Union[str, Path, dict]) -> dict:
    """
    A config from a YAML file or a dict, merged on top of DEFAULTS.
    """
    return _merge(copy.deepcopy(DEFAULTS), _read(source))


def _read(source: Union[str, Path, dict], folder: Optional[Path] = None) -> dict:
    if isinstance(source, dict):
        raw = copy.deepcopy(source)
    else:
        path = Path(source)
        if folder is not None and not path.is_absolute():
            path = folder / path
        with open(path) as f:
            raw = yaml.safe_load(f) or {}
        folder = path.parent
    base = raw.pop("base", None)
    return _merge(_read(base, folder), raw) if base else raw


def _merge(base: dict, new: dict) -> dict:
    for key, value in new.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _merge(base[key], value)
        else:
            base[key] = copy.deepcopy(value)
    return base


def apply_overrides(config: dict, overrides: Optional[Iterable[str]]) -> dict:
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Override '{item}' must look like key.path=value.")
        path, raw = item.split("=", 1)
        keys = path.strip().split(".")
        node = config
        for key in keys[:-1]:
            node = node.setdefault(key, {})
        node[keys[-1]] = yaml.safe_load(raw)
    return config


# ------------------------------------ Building blocks ---------------------------------------
def build_params(spec: dict, base: VehicleParams) -> VehicleParams:
    params = base
    scale = spec.get("scale", 1.0)
    if scale != 1.0:
        params = params.scaled(a_y_max=scale, a_x_max=scale, a_engine=scale, v_max=scale)
    ratios = spec.get("ratios") or {}
    return params.scaled(**ratios) if ratios else params


def build_agent(spec: Optional[dict]):
    spec = dict(spec or {"type": "racing_line"})
    kind = spec.pop("type", "racing_line")
    if kind == "external":
        return None
    if kind == "racing_line":
        return RacingLineAgent(**spec)
    if kind == "planner":
        planner_name = spec.pop("planner", "sigmoid")
        planner_options = spec.pop("planner_options", {}) or {}
        predictor_name = spec.pop("predictor", "exact")
        horizon = spec.pop("prediction_horizon", 10.0)
        # One spacing rule for the ACC and the planner's re-entry check, unless told otherwise.
        for key in ("t_hw", "d_offset"):
            if key in spec:
                planner_options.setdefault(key, spec[key])
        planner = PLANNERS[planner_name](**planner_options)
        return PlannerAgent(planner, predictor=PREDICTORS[predictor_name](horizon=horizon), **spec)
    raise ValueError(f"Unknown agent type '{kind}'. Known: {sorted(AGENTS)} or 'external'.")


@dataclass
class Scenario:
    """ A built scenario: the simulator plus what is needed to judge and plot a run. """
    config: dict
    track: CornerTrack
    simulator: Simulator
    cars: Dict[str, Car] = field(default_factory=dict)

    def run(self) -> EpisodeResult:
        return self.simulator.run()

    def outcome(self, result: EpisodeResult) -> Outcome:
        return outcome(result, **self.config["outcome"])


def build_scenario(source: Union[str, Path, dict], overrides: Optional[Iterable[str]] = None) -> Scenario:
    """
    Config -> Scenario: track, car parameters, racing lines, agents, start states, Simulator.

    Args:
        source:    path of a YAML file, or a dict with the same structure.
        overrides: list of "key.path=value" strings applied on top of the config.

    Returns:
        Scenario (call .run() to simulate, .outcome(result) for the success criterion).
    """
    config = apply_overrides(load_config(source), overrides)
    track = CornerTrack(**config["track"])
    base = VehicleParams(**config.get("baseline", {}))
    if not config["cars"]:
        raise ValueError("The config has no cars.")

    cars: Dict[str, Car] = {}
    stations: Dict[str, float] = {}
    for name, spec in config["cars"].items():
        spec = spec or {}
        params = build_params(spec, base)
        plan = racing_line(track, params, config["v0"])
        s, v = _start(spec.get("start", {}), name, cars, stations, plan, params)
        model = MODELS[spec.get("model", config["model"])](params)
        state = start_state(track, s, plan.d_at(s), v)
        stations[name] = s
        cars[name] = Car(name, params, model, build_agent(spec.get("agent")), state, plan)

    simulator = Simulator(track, list(cars.values()), **config["sim"])
    return Scenario(config, track, simulator, cars)


def _start(start: dict, name: str, placed: Dict[str, Car], stations: Dict[str, float], plan,
           params: VehicleParams):
    if "behind" in start:
        leader_name = start["behind"]
        if leader_name not in placed:
            raise ValueError(f"Car '{name}' starts behind '{leader_name}', which must be listed before it.")
        leader = placed[leader_name]
        gap = start["tau0"] * leader.initial_state.v if "tau0" in start else start.get("gap", 5.0)
        s = stations[leader_name] - gap - 0.5 * (leader.params.length + params.length)
    else:
        s = float(start.get("s", 80.0))
    v = float(np.interp(s, plan.s, plan.trajectory.v)) + float(start.get("dv0", 0.0))
    return s, v
