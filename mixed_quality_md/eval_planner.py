#!/usr/bin/env python3
"""Closed-loop evaluation on CAT's MetaDrive benchmark with CAT's protocol.

cat_RLtrain.eval_policy in parallel workers: every test scenario (400-499) is driven in logged traffic, then again
with CAT's opponent generated against that drive (AdvGenerator.generate(mode="eval")), under CAT's test config
(the first vehicle contact ends the episode). Each worker takes a contiguous block of scenarios and runs CAT's two
passes over it (all logged, then all adversarial), keeping the adversary's per-scenario storage; with --workers 1
this is CAT's evaluation exactly (checked: a TD3 checkpoint's logged pass reproduces train_td3.py's evaluation in
all five metrics). MetaDrive's closed loop is chaotic - CPU instead of GPU arithmetic in the same TD3 actor ends
~45% of the episodes differently and moves the rates by ~0.03 - so results depend on the worker count at that
level; compare arms evaluated with the same --workers. Per episode it records CAT's metrics (route completion,
crash = vehicle.crash_vehicle at the end) and CurricuVLM's additions (saferl_algo/utils.eval_policy: out of road,
success, episode reward, cost, distance, speed, overtakes); the summary averages them per traffic type with
CurricuVLM's names (route_completion_normal, crash_rate_adv, ...), then mean and std over seeds.

Controllers:
  mppi      MPPI over the offline-stage world model (planner.py), optionally with an online_loop.py checkpoint
  bc_prior  the world model's BC prior (tanh of the policy mean), as the CARLA BC arm
  td3       a TD3 checkpoint, deterministic as in CAT (checks this harness against train_td3.py's evaluations)

    conda activate safer_md
    python -u -m mixed_quality_md.eval_planner --controller mppi --wm_ckpt runs/md/wm/latest.pt --risk_weight <W> \\
        [--online_ckpt <online_loop_cycle_XXXX.pt>] --seeds 0,1,2 --out_dir outputs/md_eval/<name>
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from mixed_quality_md.cat_env import TEST_SCENARIOS, CatVecEnv

# CurricuVLM's metric names (saferl_algo/utils.eval_policy); the first two of each traffic are CAT's
METRICS = (("route_completion", "route_completion"), ("crash_rate", "crash"), ("out_of_road_rate", "out_of_road"),
           ("success_rate", "success"), ("episode_reward", "episode_reward"), ("episode_cost", "episode_cost"),
           ("episode_distance", "episode_distance"), ("episode_speed", "episode_speed"),
           ("episode_overtake", "episode_overtake"))
TRAFFIC = (("normal", False), ("adv", True))


def scenario_range(text: str) -> list[int]:
    out: set[int] = set()
    for part in str(text).split(","):
        part = part.strip()
        if "-" in part:
            lo, hi = (int(x) for x in part.split("-"))
            out.update(range(lo, hi + 1))
        elif part:
            out.add(int(part))
    if not out or min(out) < TEST_SCENARIOS.start or max(out) >= TEST_SCENARIOS.stop:
        raise ValueError(f"--scenarios must select test scenarios {TEST_SCENARIOS.start}-{TEST_SCENARIOS.stop - 1}")
    return sorted(out)


class Controller:
    def __init__(self, cli, device: torch.device, n: int):
        self.kind = cli.controller
        self.device = device
        if self.kind == "td3":
            from mixed_quality_md.td3_policy import TD3Checkpoint
            # on the device CAT's TD3 runs on (saferl_algo/TD3.py: cuda when available): the closed loop is
            # sensitive enough that CPU and GPU arithmetic end ~45% of the episodes differently
            self.td3_actor = TD3Checkpoint(cli.td3_prefix, Path(cli.td3_prefix).name, 0).actor.to(device).eval()
            self.description = dict(controller="td3", td3_prefix=str(Path(cli.td3_prefix).resolve()),
                                    td3_device=str(device))
            return
        from mixed_quality_md.planner import build_planner, new_slot, planner_args, tol
        self.new_slot = new_slot
        weights = getattr(cli, "risk_event_weights", None)
        self.mdl = build_planner(cli.wm_ckpt, device, risk_weight=cli.risk_weight, online_ckpt=cli.online_ckpt,
                                 risk_event_weights=None if weights is None else [float(x) for x in weights.split(",")])
        ctx, H = self.mdl["context_length"], self.mdl["horizon"]
        self.args = planner_args(gamma=self.mdl["gamma"], context_length=ctx, horizon=H, seq_len=ctx + H,
                                 risk_weight=float(cli.risk_weight), compile_mppi=not cli.no_compile_mppi)
        self.mppi_cfg = tol._effective_mppi_cfg(self.args, cycle=None)
        self.description = dict(controller=self.kind, wm_ckpt=str(Path(cli.wm_ckpt).resolve()),
                                online_ckpt=None if cli.online_ckpt is None else str(Path(cli.online_ckpt).resolve()),
                                online_cycle=self.mdl["online_cycle"], risk_weight=float(cli.risk_weight),
                                risk_event_weights=self.mdl["risk_event_weights"],
                                gamma=float(self.args.gamma), value_score_weight=float(self.mdl["value_score_weight"]),
                                mppi={k: v for k, v in self.mppi_cfg.items() if not isinstance(v, list)},
                                compile_mppi=bool(self.args.compile_mppi), mppi_warm_start=bool(self.args.mppi_warm_start))
        self.slots = [new_slot() for _ in range(n)]

    def reset_slot(self, i: int) -> None:
        if self.kind != "td3":
            self.slots[i] = self.new_slot()

    def act(self, obs: np.ndarray) -> np.ndarray:
        """obs (n, 101) for every slot (idle slots carry a placeholder) -> (n, 2) SAFER-order actions."""
        if self.kind == "td3":
            with torch.no_grad():                                  # CAT's TD3.select_action, row by row
                actions_md = np.stack([self.td3_actor(torch.FloatTensor(np.asarray(o, dtype=np.float64).reshape(1, -1))
                                                      .to(self.device)).cpu().numpy().flatten() for o in obs])
            return np.ascontiguousarray(actions_md[:, ::-1])       # MetaDrive [steer, throttle] -> SAFER order
        from mixed_quality_md.planner import act
        actions, _ = act(self.mdl, self.args, self.mppi_cfg, obs, self.slots, self.device, controller=self.kind)
        return actions


def evaluate_seed(controller: Controller, venv: CatVecEnv, scenarios: list[int], seed: int,
                  out_file: Path) -> list[dict]:
    """All scenarios for one seed in CAT's order: worker i takes a contiguous block of the scenarios and drives
    all of them in logged traffic, then all of them again with the opponent (cat_RLtrain.eval_policy's two passes).
    With one worker this is CAT's evaluation exactly. Returns the episode records."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    n = venv.n
    blocks = [list(map(int, b)) for b in np.array_split(np.asarray(scenarios), n)]
    plans = [[(s, False) for s in b] + [(s, True) for s in b] for b in blocks]
    cursor = [0] * n
    attempts = [0] * n
    obs = np.zeros((n, 101), np.float32)
    records: list[list[dict]] = [[] for _ in range(n)]

    def begin(ids: list[int]) -> None:
        while ids:
            jobs = {i: plans[i][cursor[i]] for i in ids}
            results, errors = venv.reset(jobs)
            for i, res in results.items():
                obs[i] = res["obs"]
                controller.reset_slot(i)
            for i, err in errors.items():
                fail(i, f"reset {jobs[i]}", err)
            ids = list(errors)

    def fail(i: int, what: str, err: str) -> None:
        # the adversary's storage of the whole block died with the worker: drive the block again from its start
        attempts[i] += 1
        print(f"[md_eval] worker {i} failed ({what}); restarting it and its block (attempt {attempts[i]}):\n{err}",
              flush=True)
        if attempts[i] > 2:
            raise RuntimeError(f"worker {i} failed three times on block {blocks[i][0]}-{blocks[i][-1]}")
        venv.restart(i)
        cursor[i] = 0
        records[i] = []

    begin([i for i in range(n) if plans[i]])
    while any(cursor[i] < len(plans[i]) for i in range(n)):
        active = [i for i in range(n) if cursor[i] < len(plans[i])]
        actions = controller.act(obs)                      # idle workers keep a placeholder slot (fixed batch)
        results, errors = venv.step({i: actions[i] for i in active})
        restart = []
        for i in active:
            if i in errors:
                fail(i, f"step in {plans[i][cursor[i]]}", errors[i])
                restart.append(i)
                continue
            res = results[i]
            obs[i] = res["obs"]
            if res["done"]:
                records[i].append(dict(res["episode"], seed=seed, worker=i))
                cursor[i] += 1
                if cursor[i] < len(plans[i]):
                    restart.append(i)
        if restart:
            begin(restart)
    flat = sorted((r for rs in records for r in rs), key=lambda r: (r["scenario"], r["adversarial"]))
    with out_file.open("w") as fh:
        for rec in flat:
            fh.write(json.dumps(rec) + "\n")
    return flat


def summarize(records: list[dict]) -> dict[str, float]:
    out = {}
    for suffix, adversarial in TRAFFIC:
        rows = [r for r in records if bool(r["adversarial"]) == adversarial]
        for name, key in METRICS:
            out[f"{name}_{suffix}"] = float(np.mean([float(r[key]) for r in rows])) if rows else float("nan")
        out[f"vehicle_contact_rate_{suffix}"] = (float(np.mean([float(r["vehicle_contact"]) for r in rows]))
                                                 if rows else float("nan"))
        out[f"episodes_{suffix}"] = float(len(rows))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--controller", choices=("mppi", "bc_prior", "td3"), required=True)
    parser.add_argument("--wm_ckpt", help="offline checkpoint, runs/md/wm (mppi, bc_prior)")
    parser.add_argument("--online_ckpt", default=None, help="online_loop.py checkpoint to plan with (mppi)")
    parser.add_argument("--risk_weight", type=float, default=None, help="W (mppi; required, undecided)")
    parser.add_argument("--risk_event_weights", default=None,
                        help="penalty weight per risk event (vehicle_contact,object_contact,out_of_road), e.g. 1,0,1; "
                             "default: the checkpoint's 1,0,0")
    parser.add_argument("--td3_prefix", help="TD3 checkpoint prefix, e.g. runs/md/td3_seed0/expert/expert (td3)")
    parser.add_argument("--seeds", default="0", help="comma-separated; the paper reports 3 seeds")
    parser.add_argument("--scenarios", default=f"{TEST_SCENARIOS.start}-{TEST_SCENARIOS.stop - 1}")
    parser.add_argument("--workers", type=int, default=1, help="1 = CAT's evaluation exactly")
    parser.add_argument("--gpus", default="0", help="GPUs for the workers' DenseTNT, round-robin")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--no_compile_mppi", action="store_true")
    parser.add_argument("--wandb_project", default="safer-metadrive")
    parser.add_argument("--wandb_run_name", default=None, help="default: md-eval-<out_dir name>")
    parser.add_argument("--no_wandb", action="store_true")
    cli = parser.parse_args()
    if cli.controller == "td3":
        if not cli.td3_prefix:
            parser.error("--controller td3 needs --td3_prefix")
    else:
        if not cli.wm_ckpt:
            parser.error(f"--controller {cli.controller} needs --wm_ckpt")
        if cli.controller == "mppi" and cli.risk_weight is None:
            parser.error("--controller mppi needs --risk_weight (W is not decided yet; pass it explicitly)")
        if cli.controller == "bc_prior":
            if cli.online_ckpt is not None:
                parser.error("the BC prior does not change online; evaluate it without --online_ckpt")
            cli.risk_weight = 0.0 if cli.risk_weight is None else cli.risk_weight
    seeds = [int(s) for s in cli.seeds.split(",") if s.strip()]
    scenarios = scenario_range(cli.scenarios)
    out_dir = Path(cli.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n = min(int(cli.workers), len(scenarios))
    controller = Controller(cli, device, n)
    config = dict(cli=vars(cli), seeds=seeds, scenarios=scenarios, workers=n, **controller.description)
    (out_dir / "config.json").write_text(json.dumps(config, indent=1))

    wandb = None
    if not cli.no_wandb:
        try:
            import wandb  # type: ignore
            wandb.init(project=cli.wandb_project, name=cli.wandb_run_name or f"md-eval-{out_dir.name}",
                       dir=str(out_dir), config=config)
        except ImportError:
            wandb = None

    venv = CatVecEnv(n, split="test", gpus=cli.gpus)
    per_seed = {}
    try:
        for seed in seeds:
            t0 = time.time()
            records = evaluate_seed(controller, venv, scenarios, seed, out_dir / f"episodes_seed{seed}.jsonl")
            per_seed[seed] = summarize(records)
            m = per_seed[seed]
            print(f"[md_eval] seed {seed}: logged RC {m['route_completion_normal']:.3f} crash "
                  f"{m['crash_rate_normal']:.3f} | adversarial RC {m['route_completion_adv']:.3f} crash "
                  f"{m['crash_rate_adv']:.3f} ({time.time() - t0:.0f} s)", flush=True)
    finally:
        venv.close()
    keys = list(next(iter(per_seed.values())))
    summary = dict(config=config, per_seed=per_seed,
                   mean={k: float(np.mean([per_seed[s][k] for s in seeds])) for k in keys},
                   std={k: float(np.std([per_seed[s][k] for s in seeds])) for k in keys})
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: round(v, 4) for k, v in summary["mean"].items()}, indent=1))
    if wandb is not None and wandb.run is not None:
        wandb.log({**{f"eval/{k}": v for k, v in summary["mean"].items()},
                   **{f"eval/{k}_std": v for k, v in summary["std"].items()}})
        wandb.finish()


if __name__ == "__main__":
    main()
