"""
test.py
-------
Reproduces Section 6.2 of the paper:

    * 3 different intersections (Town04 (training), Town04 (other), Town03)
    * 5 traffic-density scenarios per intersection
    * 10 repeats per density   (paper §6.2)
    * Two metrics:  average travel delay   (Eq.7)
                    average collisions    (Eq.8)
    * Plots produced as PNG inside results/

Usage
-----
    python test.py --dqn_ckpt  checkpoints/dqn_ep3000.pt \
                   --dtqn_ckpt checkpoints/dtqn_ep3000.pt
"""

import argparse
import json
import os
import time
from typing import Dict, List, Tuple

import numpy as np

from config    import cfg
from carla_env import CarlaEnv
from agent     import DQNAgent
from utils     import plot_metric_comparison


# ---------------------------------------------------------------------
def run_one_episode(env: CarlaEnv, agent: DQNAgent) -> Tuple[float, int]:
    """
    Run a single greedy episode.
    Returns (travel_delay_seconds, collision_count).
    """
    state = env.reset()
    t0 = time.time()
    coll = 0
    done = False
    while not done:
        action = agent.select_action(state, greedy=True)
        next_state, _, done, info = env.step(action)
        if info.get("collision", False):
            coll += 1
        state = next_state
    return time.time() - t0, coll


def evaluate_model(model_name: str,
                   ckpt_path:  str,
                   towns:      List[str],
                   densities:  List[Tuple[int, int]],
                   n_repeats:  int = cfg.EVAL_REPEATS,
                   port:       int = cfg.CARLA_PORT) -> Dict:
    """
    Runs the full evaluation grid for one trained model and returns
    a nested dict:
        results[intersection_id][density_str] = {"travel": [...], "coll": [...]}
    """
    agent = DQNAgent(model_name=model_name)
    agent.load(ckpt_path)
    agent.epsilon = 0.0          # pure greedy

    results: Dict = {}

    for inter_id, town in enumerate(towns, start=1):
        results[inter_id] = {}
        for (ped, veh) in densities:
            key = f"Ped={ped}\nVeh={veh}"
            results[inter_id][key] = {"travel": [], "coll": []}

            for r in range(n_repeats):
                # Fresh env every density to apply the new traffic counts
                env = CarlaEnv(town=town,
                               num_vehicles=veh,
                               num_pedestrians=ped,
                               host=cfg.CARLA_HOST,
                               port=port,
                               seed=cfg.SEED + r)
                try:
                    travel, coll = run_one_episode(env, agent)
                    results[inter_id][key]["travel"].append(travel)
                    results[inter_id][key]["coll"].append(coll)
                    print(f"[{model_name}] Inter {inter_id} {key.replace(chr(10), ' ')} "
                          f"rep {r+1}/{n_repeats}: travel={travel:.2f}s coll={coll}")
                finally:
                    env.close()
                    time.sleep(1.0)
    return results


def summarize(results: Dict) -> Dict:
    """Compute means and std per (intersection, density)."""
    summary: Dict = {}
    for inter_id, densities in results.items():
        summary[inter_id] = {"travel_mean": [], "travel_std": [],
                              "coll_mean":   [], "coll_std":   [],
                              "densities":   list(densities.keys())}
        for k, vals in densities.items():
            summary[inter_id]["travel_mean"].append(float(np.mean(vals["travel"])))
            summary[inter_id]["travel_std"].append( float(np.std(vals["travel"])))
            summary[inter_id]["coll_mean"].append(  float(np.mean(vals["coll"])))
            summary[inter_id]["coll_std"].append(   float(np.std(vals["coll"])))
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dqn_ckpt",  type=str, required=False, default=None)
    ap.add_argument("--dtqn_ckpt", type=str, required=False, default=None)
    ap.add_argument("--port",      type=int, default=cfg.CARLA_PORT)
    ap.add_argument("--repeats",   type=int, default=cfg.EVAL_REPEATS)
    args = ap.parse_args()

    if args.dqn_ckpt is None and args.dtqn_ckpt is None:
        raise SystemExit("Provide at least one of --dqn_ckpt / --dtqn_ckpt")

    densities = cfg.TEST_DENSITIES
    towns     = cfg.CARLA_TEST_TOWNS    # 3 test intersections

    all_summaries: Dict[str, Dict] = {}

    if args.dqn_ckpt:
        print("\n=================  DQN evaluation  =================")
        raw = evaluate_model("dqn", args.dqn_ckpt,
                              towns, densities, args.repeats, args.port)
        all_summaries["DQN"] = summarize(raw)
        with open(os.path.join(cfg.RESULT_DIR, "dqn_eval.json"), "w") as f:
            json.dump(raw, f, indent=2)

    if args.dtqn_ckpt:
        print("\n================  DTQN evaluation  =================")
        raw = evaluate_model("dtqn", args.dtqn_ckpt,
                              towns, densities, args.repeats, args.port)
        all_summaries["DTQN"] = summarize(raw)
        with open(os.path.join(cfg.RESULT_DIR, "dtqn_eval.json"), "w") as f:
            json.dump(raw, f, indent=2)

    # ---------- Generate Fig.9-style plots ----------
    if len(all_summaries) >= 1:
        # Use whichever model has results to get the density labels
        ref = next(iter(all_summaries.values()))
        densities_lbl = ref[1]["densities"]   # intersection 1

        for inter_id in (1, 2, 3):
            # Travel delay
            travel_payload = {}
            coll_payload   = {}
            for mname, summary in all_summaries.items():
                travel_payload[mname] = {
                    "mean": summary[inter_id]["travel_mean"],
                    "std":  summary[inter_id]["travel_std"],
                }
                coll_payload[mname] = {
                    "mean": summary[inter_id]["coll_mean"],
                    "std":  summary[inter_id]["coll_std"],
                }
            plot_metric_comparison(
                densities=densities_lbl,
                results_per_model=travel_payload,
                metric_name="Travel delay (s)",
                intersection_id=inter_id,
                save_path=os.path.join(cfg.RESULT_DIR,
                                       f"travel_inter{inter_id}.png"),
                ylabel="Average of travel delay",
            )
            plot_metric_comparison(
                densities=densities_lbl,
                results_per_model=coll_payload,
                metric_name="Collision",
                intersection_id=inter_id,
                save_path=os.path.join(cfg.RESULT_DIR,
                                       f"collision_inter{inter_id}.png"),
                ylabel="Average of collision",
            )

    print(f"\nDone. Results saved to {cfg.RESULT_DIR}")


if __name__ == "__main__":
    main()
