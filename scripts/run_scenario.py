"""
Run one scenario from a YAML config and plot it.

    python scripts/run_scenario.py configs/s0_identical.yaml
    python scripts/run_scenario.py configs/s2_braking.yaml --plot results/s2.png
    python scripts/run_scenario.py configs/s2_braking.yaml --set cars.ego.ratios.a_x_max=1.3
    python scripts/run_scenario.py configs/s0_identical.yaml --set model=bicycle --set cars.ego.agent.planner=follow

"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from overtake.scenario import build_scenario
from overtake.viz import plot_episode


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", type=Path, help="YAML file in configs/")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                        help="override one config entry, e.g. cars.ego.ratios.a_x_max=1.2")
    parser.add_argument("--plot", type=Path, default=None, help="save the figure here instead of showing it")
    parser.add_argument("--no-plot", action="store_true", help="only print the outcome")
    args = parser.parse_args()

    scenario = build_scenario(args.config, args.overrides)
    result = scenario.run()
    o = scenario.outcome(result)
    print(o)
    for name, car in scenario.cars.items():
        decisions = getattr(car.agent, "decisions", None)
        if decisions is not None:
            kinds = [d.kind for _, d in decisions]
            print(f"{name}: {len(kinds)} planning steps, {kinds.count('overtake')} chose to overtake")

    if args.no_plot:
        return
    plans = {name: car.global_plan for name, car in scenario.cars.items()}
    title = args.config.stem + "".join(f"  [{o_}]" for o_ in args.overrides)
    fig = plot_episode(scenario.track, result, plans, o, title)
    if args.plot is None:
        plt.show()
    else:
        args.plot.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.plot, dpi=150, bbox_inches="tight")
        print(f"Saved {args.plot}")


if __name__ == "__main__":
    main()
