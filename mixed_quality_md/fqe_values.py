#!/usr/bin/env python3
"""Value labels for SAFER's world model on CAT's MetaDrive benchmark: fitted Q evaluation (FQE) of the expert.

The collector labels every state with the expert TD3 critic's min(Q1, Q2)(s, pi_E(s)). TD3 fits that critic to the
value of its target policy with smoothing noise (sigma 0.2 on both action dimensions) and takes the pessimistic
minimum, so on the expert's own noise-free episodes it sits far below the realised return discounted at 0.99 (mean
11.6 against 30.2). FQE evaluates the deterministic expert instead. Starting from the expert's critic, both Q heads
are fitted on every collected transition, whoever drove and with or without noise, to

    Q(s, a) = r + gamma * (1 - done) * Q_target(s', pi_E(s')),

with the expert's own action at s', no noise and no minimum; the label is V(s) = mean(Q1, Q2)(s, pi_E(s)). Episode
ends, timeouts included, are terminal, as in CAT's TD3. Held-out check (scenarios 360-399 left out of the fit): the bias against the realised return falls from -27 to -1 at episode starts and from -25 to -1 at
states a bank policy drove to before the expert took over, with mean absolute errors 28 -> 14 and 25 -> 13.

Writes <collection>/value_labels/fqe.pt: {"shards": {shard file name: float32 tensor, one value per row, 0 on terminal
rows}, "config": ...}. safer/md_dataset.MdWindowDataset(value_labels="fqe") reads it.
--holdout A-B leaves those scenarios out of the fit, reports the check on them (and on --takeover rollouts) and writes
value_labels/fqe_holdout.pt instead.

    conda activate safer_md
    python -u -m mixed_quality_md.fqe_values --collection data/metadrive/cat_mixed
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from mixed_quality_md.collect import scenario_list            # noqa: E402
from mixed_quality_md.td3_policy import load_run, sha256_file  # noqa: E402

FIELDS = ("obs", "action", "reward", "done", "transition_valid", "episode_id", "step")


def load_collection(root: Path) -> tuple[dict, list[dict], list[tuple[str, int]]]:
    """Rows of all shards (sorted, as MdWindowDataset reads them), episode metadata and (shard name, rows)."""
    cols, metas, shards = {k: [] for k in FIELDS}, [], []
    for f in sorted((root / "data").glob("w*_s*.pt")):
        p = torch.load(f, map_location="cpu", weights_only=True)
        metas += p["episodes"]
        if "obs" not in p:                              # a shard of failed jobs only
            continue
        for k in FIELDS:
            cols[k].append(p[k].numpy())
        shards.append((f.name, int(p["obs"].shape[0])))
    return {k: np.concatenate(v) for k, v in cols.items()}, metas, shards


def discounted_returns(reward: np.ndarray, step: np.ndarray, gamma: float) -> np.ndarray:
    """Realised discounted return from every transition row to its episode's end (0 on terminal rows)."""
    out = np.zeros(len(step), np.float64)
    starts = np.flatnonzero(step == 0)
    ends = np.append(starts[1:], len(step))
    for s0, e in zip(starts, ends):
        g = 0.0
        for t in range(e - 2, s0 - 1, -1):
            g = float(reward[t]) + gamma * g
            out[t] = g
    return out


def metrics(v: np.ndarray, g: np.ndarray) -> dict:
    return dict(n=int(len(v)), bias=float(np.mean(v - g)), mae=float(np.mean(np.abs(v - g))),
                corr=float(np.corrcoef(v, g)[0, 1]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--collection", default=str(REPO / "data/metadrive/cat_mixed"))
    parser.add_argument("--td3_dir", default=str(REPO / "runs/md/td3_seed0"))
    parser.add_argument("--steps", type=int, default=100_000)
    parser.add_argument("--batch", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--tau", type=float, default=0.005, help="target-network update rate (TD3's)")
    parser.add_argument("--gamma", type=float, default=0.99, help="the expert critic's discount")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--holdout", default="", help="scenarios left out of the fit and checked, e.g. 360-399")
    parser.add_argument("--takeover", default="", help="json of bank-then-expert rollouts (obs, ret) for the check")
    parser.add_argument("--eval_every", type=int, default=20_000)
    args = parser.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    root = Path(args.collection)
    t0 = time.time()
    cols, metas, shards = load_collection(root)
    meta = {m["episode_id"]: m for m in metas}
    ids, step, valid = cols["episode_id"], cols["step"], cols["transition_valid"]
    scen = np.array([meta[int(i)]["scenario"] for i in ids])
    role = np.array([meta[int(i)]["role"] for i in ids])
    timeout = np.array([meta[int(i)]["end_timeout"] for i in ids])
    held = set(scenario_list(args.holdout)) if args.holdout else set()
    fit_rows = np.flatnonzero(valid & ~np.isin(scen, sorted(held)))
    G = discounted_returns(cols["reward"], step, args.gamma)
    check_scen = np.isin(scen, sorted(held)) if held else np.ones(len(scen), bool)
    expert_rows = np.flatnonzero(valid & check_scen & np.isin(role, ["expert", "expert_vs_attack"]) & ~timeout)
    first_rows = expert_rows[step[expert_rows] == 0]
    print(f"{len(ids):,} rows, {len(fit_rows):,} transitions in the fit "
          f"({'holding out ' + args.holdout if held else 'all scenarios'}); loaded in {time.time() - t0:.0f}s", flush=True)

    expert, _ = load_run(args.td3_dir)
    actor = copy.deepcopy(expert.actor).to(dev).eval()
    critic0 = copy.deepcopy(expert.critic).to(dev).eval()
    obs = torch.as_tensor(cols["obs"], device=dev)
    act_md = torch.as_tensor(cols["action"][:, ::-1].copy(), device=dev)    # SAFER order -> MetaDrive's
    rew = torch.as_tensor(cols["reward"], device=dev).float().unsqueeze(-1)
    not_done = (1.0 - torch.as_tensor(cols["done"], device=dev).float()).unsqueeze(-1)
    fit_idx = torch.as_tensor(fit_rows, device=dev)
    with torch.no_grad():
        pi = torch.cat([actor(obs[i:i + 262144]) for i in range(0, len(obs), 262144)])

    takeover = None
    if args.takeover:
        tk = [t for t in json.load(open(args.takeover)) if not t["timeout"]]
        takeover = (torch.as_tensor(np.array([t["obs"] for t in tk], np.float32), device=dev),
                    np.array([t["ret"] for t in tk]))

    def value(net, x, kind="mean"):
        with torch.no_grad():
            q1, q2 = net(x, actor(x))
            v = torch.min(q1, q2) if kind == "min" else 0.5 * (q1 + q2)
        return v.squeeze(-1).double().cpu().numpy()

    def check(net, kind) -> dict:
        out = {"expert_states": metrics(value(net, obs[torch.as_tensor(expert_rows, device=dev)], kind), G[expert_rows]),
               "episode_starts": metrics(value(net, obs[torch.as_tensor(first_rows, device=dev)], kind), G[first_rows])}
        if takeover is not None:
            out["takeover_states"] = metrics(value(net, takeover[0], kind), takeover[1])
        return out

    def show(tag, res):
        for k, m in res.items():
            print(f"  {tag:22s} {k:15s} n={m['n']:7d} bias {m['bias']:+6.2f} MAE {m['mae']:5.2f} corr {m['corr']:.3f}",
                  flush=True)

    where = "held-out" if held else "in-sample"
    report = {"td3_critic_min": check(critic0, "min")}
    show(f"TD3 critic ({where})", report["td3_critic_min"])

    critic = copy.deepcopy(critic0).train()
    target = copy.deepcopy(critic0).eval()
    opt = torch.optim.Adam(critic.parameters(), lr=args.lr)
    t1 = time.time()
    for it in range(1, args.steps + 1):
        b = fit_idx[torch.randint(len(fit_idx), (args.batch,), device=dev)]
        with torch.no_grad():
            t1q, t2q = target(obs[b + 1], pi[b + 1])                       # row b + 1 is the next observation
            y1 = rew[b] + args.gamma * not_done[b] * t1q
            y2 = rew[b] + args.gamma * not_done[b] * t2q
        q1, q2 = critic(obs[b], act_md[b])
        loss = F.mse_loss(q1, y1) + F.mse_loss(q2, y2)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        with torch.no_grad():
            for p, tp in zip(critic.parameters(), target.parameters()):
                tp.mul_(1.0 - args.tau).add_(p, alpha=args.tau)
        if it % args.eval_every == 0 or it == args.steps:
            print(f"step {it}: loss {loss.item():.2f} ({time.time() - t1:.0f}s)", flush=True)
            report[f"fqe_step_{it}"] = check(target, "mean")
            show(f"FQE ({where})", report[f"fqe_step_{it}"])

    labels = np.zeros(len(ids), np.float32)
    with torch.no_grad():
        for i in range(0, len(obs), 262144):
            labels[i:i + 262144] = value(target, obs[i:i + 262144]).astype(np.float32)
    labels[~valid] = 0.0
    per_shard, start = {}, 0
    for name, n in shards:
        per_shard[name] = torch.from_numpy(labels[start:start + n].copy())
        start += n
    files = expert.files()
    config = dict(method="FQE of the deterministic expert, V(s) = mean(Q1, Q2)(s, pi_E(s))", steps=args.steps,
                  batch=args.batch, lr=args.lr, tau=args.tau, gamma=args.gamma, seed=args.seed, holdout=args.holdout,
                  init="the expert's TD3 critic", transitions_fit=int(len(fit_rows)),
                  expert={k: dict(path=v, sha256=sha256_file(v)) for k, v in files.items()},
                  collection_config_sha256=sha256_file(root / "config.json"), check=report)
    out_dir = root / "value_labels"
    out_dir.mkdir(exist_ok=True)
    out = out_dir / ("fqe_holdout.pt" if held else "fqe.pt")
    tmp = out.with_name(f".{out.name}.tmp")
    torch.save({"shards": per_shard, "config": config}, tmp)
    tmp.replace(out)
    (out_dir / (out.stem + ".json")).write_text(json.dumps(config, indent=1))
    print(f"wrote {out} ({len(per_shard)} shards); label mean on transitions {labels[valid].mean():.2f} "
          f"(collector's TD3 labels: see config.json); {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
