#!/usr/bin/env python3
"""SAFER's online adaptation on CAT's MetaDrive benchmark.

The CARLA online loop (safer/train_online_loop.py with the paper's settings) on
MetaDrive. MPPI over the offline-stage world model drives --workers MetaDrive engines on the training scenarios
0-399 under CAT's training rules (a vehicle contact gives -1 and does not end the episode). After every burst of
256 transitions (summed over workers) the model adapts with update-to-data 0.125 on batches of 16 windows, half
from the offline collection and half online (half of those from the burst): the dynamics on the fast timescale,
the reward and continuation scorers on detached rollouts, the live risk head on the recorded events. Then the
planner's scorer targets take an EMA step of 1-(1-0.1)^(256/1000) and its risk head one of 0.1. The value
ensemble, the BC prior and the observation encoder stay frozen. One cycle is 1000 transitions; a checkpoint in
train_online_loop's format is written every cycle, and a snapshot is kept every 100 cycles. Losses, optimizers,
EMA updates, update budget and checkpoints are train_online_loop's functions; the settings are
planner.CARLA_ONLINE_SETTINGS.

What differs from the CARLA loop, because of MetaDrive:
- traffic: each worker drives pairs of episodes as in the collection and CAT's evaluation - a training scenario in
  logged traffic, then again with CAT's opponent generated against that drive;
- windows: every transition is a keyframe and contexts at an episode start are padded as at run time
  (md_dataset.episode_window, the offline-stage windows). An episode still being driven enters training as its prefix
  so far, with the unknown future masked, and is never cut into segments (a cut would turn real history into
  start padding); "recent" windows are those whose keyframe was collected in the current burst;
- the replay keeps the most recent --max_buffer_transitions transitions of finished episodes (CARLA kept 60
  segments of 64 steps) plus the episodes being driven;
- the risk head's braking-monotonicity hinge is off (--risk_online_mono_weight 0; CARLA: 1). CAT's traffic replays
  the logs and does not react to the ego, so braking, or driving slower than the logged car, can cause a rear-end
  contact - which the hinge forbids the head to predict. With the hinge, the online head's rising risk estimates
  could only be met by braking, and the planner slowed down and was hit from behind;
- every MPPI step starts from the BC prior's current chunk (planner.MD_SETTINGS mppi_warm_start=False; CARLA carries
  the shifted previous plan): the TD3-distilled prior drives at the action bounds, and the warm start pulled the
  executed actions towards the middle (planner.py).

Every finished episode is appended to <out_dir>/episodes.jsonl.

    conda activate safer_md
    python -u -m mixed_quality_md.online_loop --wm_ckpt runs/md/wm/latest.pt \\
        --md_collection_dir data/metadrive/cat_mixed --out_dir runs/md/online_<name> \\
        --risk_weight <W> --total_cycles <N>
"""
from __future__ import annotations

import argparse
import json
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from mixed_quality_md.cat_env import EVENTS, RISK_EVENT_INDEX, CatVecEnv
from mixed_quality_md.collect import scenario_list
from mixed_quality_md.planner import act, build_planner, new_slot, planner_args, tol

from md_dataset import RISK_EVENT_COLUMNS, RISK_EVENTS, MdWindowDataset, episode_window  # noqa: E402  (path set by planner)

if tuple(EVENTS.index(RISK_EVENT_COLUMNS[name]) for name in RISK_EVENTS) != RISK_EVENT_INDEX:
    raise RuntimeError("cat_env.RISK_EVENT_INDEX does not match md_dataset's risk-event columns")

wandb = tol.wandb
PLAN_METRICS = ("mppi/return_best_mean", "mppi/score_best_mean", "mppi/bc_policy_score_mean",
                "mppi/best_vs_bc_score_mean", "mppi/elite_weighted_vs_bc_score_mean", "mppi/compiled_graph")
EPISODE_METRICS = ("route_completion", "vehicle_contact", "crash", "success", "out_of_road", "episode_return",
                   "steps", "end_timeout")


class OnlineEpisode:
    """One online episode in md_dataset's row layout: rows 0..T, row T the latest (or terminal) observation."""

    def __init__(self, obs: np.ndarray, *, scenario: int, adversarial: bool, worker: int, env_step: int):
        self.obs = [np.asarray(obs, dtype=np.float32)]
        self.action, self.reward, self.done, self.components, self.risk = [], [], [], [], []
        self.scenario, self.adversarial, self.worker, self.start_env_step = scenario, adversarial, worker, env_step
        self.fresh_from = 0                 # first transition collected since the last burst
        self.meta: dict | None = None       # end-of-episode metrics once finished
        self._cols: dict | None = None

    @property
    def T(self) -> int:
        return len(self.action)

    def add(self, action: np.ndarray, result: dict) -> None:
        self.action.append(np.asarray(action, dtype=np.float32))
        self.reward.append(float(result["reward"]))
        self.done.append(bool(result["done"]))
        self.components.append(result["reward_components"])
        self.risk.append(np.asarray(result["events"], dtype=bool)[list(RISK_EVENT_INDEX)])
        self.obs.append(np.asarray(result["obs"], dtype=np.float32))
        self._cols = None

    def columns(self) -> dict[str, np.ndarray]:
        if self._cols is None:
            T = self.T

            def rows(values, shape, dtype):
                out = np.zeros((T + 1, *shape), dtype=dtype)
                if T:
                    out[:T] = np.asarray(values, dtype=dtype).reshape(T, *shape)
                return out

            self._cols = dict(
                obs=np.stack(self.obs).astype(np.float32), action=rows(self.action, (2,), np.float32),
                reward=rows(self.reward, (), np.float32), done=rows(self.done, (), bool),
                reward_components=rows(self.components, (5,), np.float32),
                risk_events=rows(self.risk, (len(RISK_EVENTS),), bool),
            )
        return self._cols


def sample_windows(episodes: list[OnlineEpisode], n: int, rng: np.random.Generator, ctx: int, H: int, *,
                   fresh_only: bool) -> list[dict]:
    """n windows with keyframes drawn uniformly over the episodes' transitions (fresh_only: this burst's)."""
    if n <= 0 or not episodes:
        return []
    lo = np.array([ep.fresh_from if fresh_only else 0 for ep in episodes])
    counts = np.array([max(0, ep.T - int(l)) for ep, l in zip(episodes, lo)], dtype=np.float64)
    if counts.sum() <= 0:
        return []
    picks = rng.choice(len(episodes), size=n, p=counts / counts.sum())
    windows = []
    for e in picks:
        ep = episodes[int(e)]
        k = int(lo[e]) + int(rng.integers(int(counts[e])))
        windows.append(episode_window(ep.columns(), 0, ep.T, k, ctx, H))
    return windows


def md_supervised_batch(model, batch: dict[str, torch.Tensor], *, ctx: int, H: int,
                        device: torch.device) -> dict[str, torch.Tensor]:
    """train_online_loop._build_chunk_supervised_batch for MetaDrive windows.

    The observation encoder is frozen online, as the CARLA input encoders are, so the latents are computed without
    gradient; the future latents are the encoder targets as in the offline stage (train_chunk_bc with md_observations).
    """
    obs = batch["obs"].to(device, non_blocking=True).float()
    with torch.no_grad():
        z_seq = model.encode_md_observations(obs[:, :ctx + H]).detach()
    act_ = batch["act"].to(device, non_blocking=True).float().clamp(-1.0, 1.0)
    act_mask = batch["act_mask"].to(device, non_blocking=True).float()
    rew = batch["rew"].to(device, non_blocking=True).float()
    components = batch["reward_components"].to(device, non_blocking=True).float()
    events = batch["safety_events"].to(device, non_blocking=True).float()
    done = batch["done"].to(device, non_blocking=True).float()
    transition_valid = batch["transition_valid"].to(device, non_blocking=True).bool()
    next_obs_valid = batch["next_obs_valid"].to(device, non_blocking=True).bool()
    B = int(obs.shape[0])
    actions_context = torch.zeros(B, ctx, act_.shape[-1], device=device, dtype=act_.dtype)
    actions_context[:, 1:] = act_[:, :ctx - 1]
    fs = ctx - 1
    dones_future = done[:, fs:fs + H].contiguous()
    mask_future = act_mask[:, fs:fs + H, 0] * transition_valid[:, fs:fs + H].to(act_mask.dtype)
    transition_valid_future = tol._valid_future_mask(dones_future, mask_future)
    state_valid = transition_valid_future & next_obs_valid[:, fs:fs + H]
    no_valeo = torch.zeros_like(dones_future, dtype=torch.bool)   # no CARLA (ValeoAction) factors
    return {
        "z_context": z_seq[:, :ctx].contiguous(),
        "actions_context": actions_context,
        "actions_future": act_[:, fs:fs + H].contiguous(),
        "z_target": z_seq[:, ctx:ctx + H].contiguous(),
        "state_context": None,
        "state_target": None,
        "rewards": rew[:, fs:fs + H].contiguous(),
        "reward_factors": None,
        "terminal_reward": None,
        "terminal_reward_valid": no_valeo,
        "reward_factor_valid": no_valeo,
        "reward_components": components[:, fs:fs + H].contiguous(),
        "safety_events": events[:, fs:fs + H].contiguous(),
        "dones": dones_future,
        "value_rewards": rew[:, fs:].contiguous(),
        "value_dones": done[:, fs:].contiguous(),
        "transition_valid": transition_valid_future,
        "state_valid": state_valid,
        "value_valid": state_valid,
        "value_targets": None,
        "task_ids": torch.zeros(B, dtype=torch.long, device=device),
    }


def forever(loader):
    while True:
        for batch in loader:
            yield batch


class Adapter:
    """train_online_loop.run_phase_ac_simdist's update step and per-phase EMA updates (scope ema_scorers,
    --risk_online, no online value), fed with MetaDrive batches."""

    def __init__(self, args, mdl: dict, opts: dict, offline_loader, device: torch.device, ema_state: dict,
                 rng: np.random.Generator):
        self.args, self.mdl, self.opts, self.device, self.ema_state, self.rng = args, mdl, opts, device, ema_state, rng
        self.model = mdl["chunk_world_model"]
        self.offline = forever(offline_loader)
        self.loss_rms_state = ema_state.setdefault("loss_rms", {
            "latent_loss": None, "reward_loss": None, "reward_factor_loss": None,
            "reward_consistency_loss": None, "cont_loss": None, "state_loss": None,
        })
        self.ctx, self.H = int(args.context_length), int(args.horizon)

    def run(self, n_updates: int, replay: list[OnlineEpisode], recent: list[OnlineEpisode], scorer_tau: float,
            global_step: int, wandb_on: bool) -> int:
        args, mdl, opts, model, device = self.args, self.mdl, self.opts, self.model, self.device
        tol._set_trainable(model, False, True)
        groups = tol._activate_online_phase_param_groups(model, str(args.online_update_scope), opts)
        dyn_params = [p for _, p in groups["world"]]
        scorer_params = [p for _, p in groups["scorer"]]
        dyn_opt, dyn_sc, scorer_opt, risk_opt = opts["dyn_opt"], opts["dyn_sc"], opts["scorer_opt"], opts["risk_opt"]
        risk_live = mdl["risk_head_live"]
        risk_params = list(risk_live.parameters())
        risk_live.train()
        for p in risk_params:
            p.requires_grad = True
        n_keys = sum(max(0, ep.T) for ep in replay)
        scorer_ok = scorer_bad = risk_ok = risk_bad = 0
        for step in range(1, n_updates + 1):
            offline = next(self.offline)
            B_total = int(offline["obs"].shape[0])
            B_on = tol._online_count(B_total, float(args.online_model_frac), n_keys > 0)
            recent_frac = min(1.0, max(0.0, float(args.recent_online_frac)))
            n_recent = (min(B_on, max(1, int(round(B_on * recent_frac))))
                        if B_on > 0 and recent_frac > 0.0 and any(ep.T > ep.fresh_from for ep in recent) else 0)
            windows = sample_windows(recent, n_recent, self.rng, self.ctx, self.H, fresh_only=True)
            n_recent = len(windows)
            windows += sample_windows(replay, B_on - n_recent, self.rng, self.ctx, self.H, fresh_only=False)
            B_on = len(windows)
            B_ex = B_total - B_on
            if windows:
                online = {k: torch.stack([w[k] for w in windows]) for k in windows[0]}
                batch = {k: torch.cat([offline[k][:B_ex], online[k]]) for k in online}
            else:
                batch = dict(offline)
            bb = md_supervised_batch(model, batch, ctx=self.ctx, H=self.H, device=device)
            tol._assert_finite_tensor("simdist/z_context", bb["z_context"])
            for opt in (dyn_opt, scorer_opt, risk_opt):
                opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=False):
                objectives, metrics, _ = tol._chunk_supervised_losses(
                    model, bb, args, self.loss_rms_state, risk_head=risk_live)
            world_objective, scorer_objective, risk_objective = (
                objectives["world"], objectives["scorer"], objectives["risk"])
            tol._assert_finite_tensor("simdist/world_objective", world_objective)
            dyn_sc.scale(world_objective).backward()
            tol._assert_finite_tensor("simdist/scorer_objective", scorer_objective)
            scorer_objective.backward()
            if risk_objective is not None:
                tol._assert_finite_tensor("simdist/risk_objective", risk_objective)
                risk_objective.backward()
            dyn_sc.unscale_(dyn_opt)
            if not tol._grads_finite(dyn_params):
                dyn_opt.zero_grad(set_to_none=True)
                grad_nonfinite, grad_norm = 1.0, 0.0
            else:
                grad_nonfinite, grad_norm = 0.0, tol._grad_norm(dyn_params)
                torch.nn.utils.clip_grad_norm_(dyn_params, float(args.world_grad_clip))
                dyn_sc.step(dyn_opt)
            if not tol._grads_finite(scorer_params):
                scorer_opt.zero_grad(set_to_none=True)
                scorer_grad_nonfinite, scorer_grad_norm = 1.0, 0.0
                scorer_bad += 1
            else:
                scorer_grad_nonfinite, scorer_grad_norm = 0.0, tol._grad_norm(scorer_params)
                torch.nn.utils.clip_grad_norm_(scorer_params, float(args.online_scorer_grad_clip))
                scorer_opt.step()
                scorer_ok += 1
            if risk_objective is None:
                risk_grad_nonfinite, risk_grad_norm = 0.0, 0.0
            elif not tol._grads_finite(risk_params):
                risk_opt.zero_grad(set_to_none=True)
                risk_grad_nonfinite, risk_grad_norm = 1.0, 0.0
                risk_bad += 1
            else:
                risk_grad_nonfinite, risk_grad_norm = 0.0, tol._grad_norm(risk_params)
                torch.nn.utils.clip_grad_norm_(risk_params, float(args.risk_online_grad_clip))
                risk_opt.step()
                risk_ok += 1
            dyn_sc.update()
            for opt in (dyn_opt, scorer_opt, risk_opt):
                opt.zero_grad(set_to_none=True)
            global_step += 1
            if wandb_on and (step == n_updates or (int(args.log_every) > 0 and global_step % int(args.log_every) == 0)):
                payload = {k: float(v.detach().cpu()) if torch.is_tensor(v) else float(v) for k, v in metrics.items()}
                payload.update({
                    "loop/online_model_frac_actual": B_on / max(1, B_total),
                    "loop/recent_online_frac_actual": n_recent / max(1, B_on),
                    "loop/trainable_world_params": float(sum(p.numel() for p in dyn_params)),
                    "loop/trainable_scorer_params": float(sum(p.numel() for p in scorer_params)),
                    "loop/trainable_risk_params": float(sum(p.numel() for p in risk_params)),
                    "grad/world_norm": grad_norm, "grad/world_nonfinite": grad_nonfinite,
                    "grad/scorer_norm": scorer_grad_norm, "grad/scorer_nonfinite": scorer_grad_nonfinite,
                    "grad/risk_norm": risk_grad_norm, "grad/risk_nonfinite": risk_grad_nonfinite,
                })
                wandb.log(payload, step=global_step)
        # once per phase, as run_phase_ac_simdist: the planner's risk head, then the scorer targets
        tol._update_risk_head_target(mdl, risk_live, args, self.ema_state, successful_steps=risk_ok,
                                     nonfinite_steps=risk_bad, step=global_step)
        live_finite = all(bool(torch.isfinite(p.detach()).all())
                          for module in tol._live_scorer_modules(model).values() for p in module.parameters())
        if scorer_ok <= 0 or scorer_bad > 0 or not live_finite:
            print(f"[md_online] EMA scorer target not updated: finite_steps={scorer_ok} nonfinite_steps={scorer_bad} "
                  f"live_params_finite={live_finite}", flush=True)
            if wandb_on:
                wandb.log({"target_scorer/update_applied": 0.0, "target_scorer/live_optimizer_steps": scorer_ok,
                           "target_scorer/nonfinite_steps": scorer_bad,
                           "target_scorer/live_params_finite": float(live_finite)}, step=global_step)
        else:
            before, after = tol._update_scorer_targets(model, mdl["target_scorers"], scorer_tau)
            count = int(self.ema_state.get("target_scorer_updates", 0)) + 1
            self.ema_state["target_scorer_updates"] = count
            if wandb_on:
                wandb.log({"target_scorer/update_applied": 1.0, "target_scorer/update_count": count,
                           "target_scorer/tau": scorer_tau, "target_scorer/live_target_rel_before": before,
                           "target_scorer/live_target_rel_after": after,
                           "target_scorer/live_optimizer_steps": scorer_ok, "target_scorer/nonfinite_steps": scorer_bad,
                           "target_scorer/live_params_finite": 1.0}, step=global_step)
        # collection must run without dropout (train_online_loop sets eval mode after every burst)
        model.eval()
        return global_step


def episode_summary(episodes: list[dict]) -> dict[str, float]:
    out = {}
    for traffic, rows in (("all", episodes), ("logged", [e for e in episodes if not e["adversarial"]]),
                          ("adversarial", [e for e in episodes if e["adversarial"]])):
        if rows:
            out[f"online/{traffic}/episodes"] = float(len(rows))
            for key in EPISODE_METRICS:
                out[f"online/{traffic}/{key}"] = float(np.mean([float(e[key]) for e in rows]))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--wm_ckpt", required=True, help="offline checkpoint, runs/md/wm (train_chunk_bc.py, md_vector)")
    parser.add_argument("--md_collection_dir", required=True, help="offline collection (mixed_quality_md/collect.py)")
    parser.add_argument("--out_dir", required=True, help="checkpoints, episodes.jsonl")
    parser.add_argument("--risk_weight", type=float, required=True, help="W in the planner score (undecided)")
    parser.add_argument("--risk_event_weights", default=None,
                        help="penalty weight per risk event (vehicle_contact,object_contact,out_of_road), e.g. 1,1,1; "
                             "default: the checkpoint's 1,0,0")
    parser.add_argument("--total_cycles", type=int, required=True, help="cycles of 1000 transitions (undecided)")
    parser.add_argument("--risk_online_mono_weight", type=float, default=0.0,
                        help="weight of the risk head's braking-monotonicity hinge online; 0 on MetaDrive, whose "
                             "log-replay traffic does not react to the ego (CARLA_ONLINE_SETTINGS: 1)")
    parser.add_argument("--workers", type=int, default=4, help="MetaDrive workers (CARLA ran 4 towns)")
    parser.add_argument("--gpus", default="0", help="GPUs for the workers' DenseTNT, round-robin")
    parser.add_argument("--scenarios", default="0-399", help="training scenarios")
    parser.add_argument("--max_buffer_transitions", type=int, default=3840,
                        help="finished-episode replay, in transitions (CARLA: 60 segments x 64 steps)")
    parser.add_argument("--seed", type=int, default=2021)
    parser.add_argument("--loader_workers", type=int, default=2)
    parser.add_argument("--no_compile_mppi", action="store_true", help="eager MPPI (smoke tests)")
    parser.add_argument("--wandb_project", default="safer-metadrive")
    parser.add_argument("--wandb_run_name", default=None, help="default: md-online-<out_dir name>")
    parser.add_argument("--no_wandb", action="store_true")
    cli = parser.parse_args()

    out_dir = Path(cli.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cli.seed)
    scenarios = scenario_list(cli.scenarios)

    event_weights = None if cli.risk_event_weights is None else [float(x) for x in cli.risk_event_weights.split(",")]
    mdl = build_planner(cli.wm_ckpt, device, risk_weight=cli.risk_weight, risk_online=True,
                        risk_event_weights=event_weights)
    ctx, H = mdl["context_length"], mdl["horizon"]
    args = planner_args(
        gamma=mdl["gamma"], context_length=ctx, horizon=H, seq_len=ctx + H, ckpt_dir=str(out_dir),
        total_cycles=int(cli.total_cycles), risk_weight=float(cli.risk_weight), seed=int(cli.seed),
        compile_mppi=not cli.no_compile_mppi, risk_online_mono_weight=float(cli.risk_online_mono_weight),
    )
    opts = tol._build_opts(args, mdl, device)
    start_cycle, global_step, ema_state, prev_run_id = tol.load_ckpt(args, mdl, device, opts)
    resumed_weights = [float(x) for x in mdl["risk_head"].event_weights.tolist()]   # a resumed run restores its own
    if resumed_weights != mdl["risk_event_weights"]:
        raise RuntimeError(f"{out_dir} was run with risk-event weights {resumed_weights}, not {mdl['risk_event_weights']}")
    ema_state = dict(ema_state or {})
    md_state = ema_state.setdefault("md", {})
    n_seen = int(md_state.get("env_steps", 0))          # cycles complete at the first burst after a boundary
    prev_warm = md_state.get("mppi_warm_start")
    if prev_warm is not None and bool(prev_warm) != bool(args.mppi_warm_start):
        raise RuntimeError(f"{out_dir} was run with mppi_warm_start={prev_warm}, not {args.mppi_warm_start}")
    prev_mono = md_state.get("risk_online_mono_weight")
    if prev_mono is not None and float(prev_mono) != float(cli.risk_online_mono_weight):
        raise RuntimeError(f"{out_dir} was run with --risk_online_mono_weight {prev_mono}, not {cli.risk_online_mono_weight}")
    md_state.update(wm_ckpt=str(Path(cli.wm_ckpt).resolve()), model_config=mdl["model_config"],
                    risk_online_mono_weight=float(cli.risk_online_mono_weight),
                    mppi_warm_start=bool(args.mppi_warm_start))
    mppi_cfg = tol._effective_mppi_cfg(args, cycle=None)
    target_steps = int(args.total_cycles) * int(args.min_collect_steps)
    rng = np.random.default_rng([int(cli.seed), int(start_cycle)])

    run_name = cli.wandb_run_name or f"md-online-{out_dir.name}"
    wandb_on = (not cli.no_wandb) and wandb is not None
    run_id = prev_run_id
    if wandb_on:
        run = wandb.init(project=cli.wandb_project, name=run_name, id=prev_run_id, resume="allow",
                         dir=str(out_dir), config=dict(cli=vars(cli), planner={k: getattr(args, k) for k in sorted(
                             vars(args))}, model_config=mdl["model_config"]))
        run_id = run.id

    dataset = MdWindowDataset(cli.md_collection_dir, context_length=ctx, horizon=H)
    loader = DataLoader(dataset, batch_size=int(args.batch_size), shuffle=True, drop_last=True,
                        num_workers=int(cli.loader_workers), pin_memory=device.type == "cuda",
                        persistent_workers=int(cli.loader_workers) > 0,
                        generator=torch.Generator().manual_seed(int(cli.seed) + int(start_cycle)))
    adapter = Adapter(args, mdl, opts, loader, device, ema_state, rng)
    mdl["chunk_world_model"].eval()

    n = int(cli.workers)
    venv = CatVecEnv(n, split="train", crash_vehicle_done=False, gpus=cli.gpus)
    workers = [dict(episode=None, slot=None, pending_adv=None) for _ in range(n)]
    buffer: deque[OnlineEpisode] = deque()
    recent_completed: list[OnlineEpisode] = []
    finished_since_log: list[dict] = []
    plan_sums: dict[str, float] = {}
    plan_calls = 0
    failures = 0
    episodes_log = (out_dir / "episodes.jsonl").open("a")

    def start(ids: list[int]) -> None:
        """Begin the next episode on these workers: the adversarial half of a pending pair, or a new scenario."""
        nonlocal failures
        todo = list(ids)
        for _attempt in range(3):
            jobs = {}
            for i in todo:
                pending = workers[i]["pending_adv"]
                jobs[i] = (pending, True) if pending is not None else (int(rng.choice(scenarios)), False)
            results, errors = venv.reset(jobs)
            for i, res in results.items():
                scenario, adversarial = jobs[i]
                workers[i].update(pending_adv=None if adversarial else scenario, slot=new_slot(),
                                  episode=OnlineEpisode(res["obs"], scenario=scenario, adversarial=adversarial,
                                                        worker=i, env_step=n_seen))
            for i, err in errors.items():
                failures += 1
                print(f"[md_online] worker {i} failed to reset {jobs[i]}; restarting it:\n{err}", flush=True)
                venv.restart(i)
                workers[i].update(pending_adv=None, episode=None, slot=None)
            todo = list(errors)
            if not todo:
                return
        raise RuntimeError(f"workers {todo} failed to reset three times")

    last_burst_seen = start_seen = n_seen
    update_credit = float(md_state.get("update_credit", 0.0))
    last_ckpt_cycle = int(start_cycle)
    t_collect = t_update = 0.0
    t0 = time.perf_counter()
    print(f"[md_online] {n} workers, scenarios {cli.scenarios}, risk_weight {cli.risk_weight}, "
          f"risk_online_mono_weight {args.risk_online_mono_weight}, mppi_warm_start {args.mppi_warm_start}, "
          f"cycles {start_cycle}->{args.total_cycles} ({n_seen}->{target_steps} transitions), gamma {args.gamma}, "
          f"compile_mppi {args.compile_mppi}, offline windows {len(dataset)}", flush=True)
    try:
        start(list(range(n)))
        while n_seen < target_steps:
            tc = time.perf_counter()
            obs = np.stack([w["episode"].obs[-1] for w in workers])
            actions, plan_metrics = act(mdl, args, mppi_cfg, obs, [w["slot"] for w in workers], device)
            plan_calls += 1
            for key in PLAN_METRICS:
                if key in plan_metrics:
                    plan_sums[key] = plan_sums.get(key, 0.0) + float(plan_metrics[key])
            results, errors = venv.step({i: actions[i] for i in range(n)})
            ended = []
            for i in range(n):
                if i in errors:
                    failures += 1
                    print(f"[md_online] worker {i} failed mid-episode (episode dropped); restarting it:\n"
                          f"{errors[i]}", flush=True)
                    venv.restart(i)
                    workers[i].update(pending_adv=None, episode=None, slot=None)
                    ended.append(i)
                    continue
                ep, res = workers[i]["episode"], results[i]
                ep.add(actions[i], res)
                n_seen += 1
                if res["done"]:
                    ep.meta = dict(res["episode"], env_step=n_seen, global_step=global_step, worker=i)
                    buffer.append(ep)
                    recent_completed.append(ep)
                    finished_since_log.append(ep.meta)
                    episodes_log.write(json.dumps(ep.meta) + "\n")
                    ended.append(i)
            if ended:
                start(ended)
            t_collect += time.perf_counter() - tc

            fresh = n_seen - last_burst_seen
            if fresh < int(args.collect_burst_steps) and n_seen < target_steps:
                continue
            # ---- burst: adapt, then EMA the planner's targets (train_online_loop._rank0_burst_callback)
            tu = time.perf_counter()
            total = sum(ep.T for ep in buffer)
            while buffer and total - buffer[0].T >= int(cli.max_buffer_transitions):
                total -= buffer.popleft().T
            live = [w["episode"] for w in workers if w["episode"] is not None and w["episode"].T > 0]
            replay, recent = list(buffer) + live, recent_completed + live
            updates, update_credit = tol._interleaved_update_budget(fresh, float(args.online_utd), update_credit,
                                                                    10 ** 12)
            scorer_tau = tol._burst_scorer_ema_tau(float(args.online_scorer_ema_tau), fresh,
                                                   int(args.min_collect_steps))
            if updates > 0:
                global_step = adapter.run(updates, replay, recent, scorer_tau, global_step, wandb_on)
            for ep in live:
                ep.fresh_from = ep.T
            recent_completed.clear()
            last_burst_seen = n_seen
            t_update += time.perf_counter() - tu
            cycle = min(int(args.total_cycles), n_seen // int(args.min_collect_steps))
            if wandb_on:
                payload = {
                    "loop/env_steps": n_seen, "loop/cycle": cycle, "loop/burst_collected_steps": fresh,
                    "loop/burst_updates": updates, "loop/update_credit": update_credit,
                    "loop/burst_scorer_ema_tau": scorer_tau, "loop/replay_transitions": sum(ep.T for ep in replay),
                    "loop/replay_episodes": len(buffer), "loop/worker_failures": failures,
                    "time/collect_s": t_collect, "time/update_s": t_update,
                    "time/env_steps_per_s": (n_seen - start_seen) / max(1e-6, time.perf_counter() - t0),
                }
                payload.update({k: v / max(1, plan_calls) for k, v in plan_sums.items()})
                wandb.log(payload, step=global_step)
            plan_sums, plan_calls = {}, 0
            if cycle > last_ckpt_cycle:
                # as train_online_loop: a cycle completes at the first burst after its last transition
                summary = episode_summary(finished_since_log)
                finished_since_log = []
                episodes_log.flush()
                if wandb_on and summary:
                    wandb.log(summary, step=global_step)
                md_state.update(env_steps=n_seen, update_credit=update_credit)
                tol.save_ckpt(args, mdl, cycle, global_step, ema_state, run_id, opts)
                last_ckpt_cycle = cycle
                rate = (n_seen - start_seen) / max(1e-6, time.perf_counter() - t0)
                print(f"[md_online] cycle {cycle}/{args.total_cycles}: {n_seen} transitions, {global_step} updates, "
                      f"{rate:.1f} transitions/s, RC {summary.get('online/all/route_completion', float('nan')):.3f}, "
                      f"contact {summary.get('online/all/vehicle_contact', float('nan')):.3f}", flush=True)
    finally:
        episodes_log.close()
        venv.close()
    if wandb_on:
        wandb.finish()


if __name__ == "__main__":
    main()
