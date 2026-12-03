"""Run or resume one budget-matched AlphaSAGE mining experiment."""

import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import random
import signal
import time

import numpy as np
import torch
from gfn.modules import DiscretePolicyEstimator
from gfn.samplers import Sampler
from gfn.utils.modules import NeuralNet
from torch import nn

from alphagen.data.expression import Feature, Ref
from alphagen_qlib.stock_data import FeatureType, StockData
from alpha_gfn.alpha_pool import AlphaPoolGFN
from alpha_gfn.config import CONSTANTS, DELTA_TIMES, FEATURES, HIDDEN_DIM, LEARNING_RATE, OPERATORS
from alpha_gfn.experiment import StudyEnv, batch_loss, pack
from alpha_gfn.gflownet import EntropyTBGFlowNet
from alpha_gfn.modules import SequenceEncoder


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/extension_study.json"
CONTINUATION = ROOT / "configs/extension_10000.json"
POOL_FIELDS = ("size", "exprs", "values", "embeddings", "single_ics", "mutual_ics", "weights", "eval_cnt")


def write_json(path, obj):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def write_torch(path, obj):
    temporary = path.with_suffix(".tmp")
    torch.save(obj, temporary)
    temporary.replace(path)


def build_policy(backbone, env, settings):
    forward_head = NeuralNet(input_dim=HIDDEN_DIM, output_dim=env.n_actions, n_hidden_layers=0)
    backward_head = NeuralNet(input_dim=HIDDEN_DIM, output_dim=env.n_actions - 1, n_hidden_layers=0)
    pf = DiscretePolicyEstimator(nn.Sequential(backbone, forward_head), env.n_actions, env.preprocessor)
    pb = DiscretePolicyEstimator(nn.Sequential(backbone, backward_head), env.n_actions, env.preprocessor,
                                 is_backward=True)
    loss_fn = EntropyTBGFlowNet(pf=pf, pb=pb, entropy_coef=settings["entropy_coef"],
                                entropy_temperature=settings["entropy_temperature"]).to(env.device)
    params = [*backbone.parameters(), *forward_head.parameters(), *backward_head.parameters(), loss_fn.logZ]
    return loss_fn, torch.optim.Adam(params, lr=LEARNING_RATE)


def metrics(attempts, elapsed, env, losses, replay):
    rows = env.rows
    return dict(attempts=attempts, elapsed_seconds=elapsed, gpu_hours=elapsed / 3600,
                updates=len(losses), evaluated=env.pool.eval_cnt, valid=sum(row["valid"] for row in rows),
                unique=len({row["expr"] for row in rows if row["valid"]}),
                unique_syntax=len({row["expr"] for row in rows if row["expr"] is not None}),
                pool_size=env.pool.size, losses=losses, replay=replay,
                gpu=torch.cuda.get_device_name(env.device))


def checkpoint_origin(source, state):
    attempts = state["attempts"]

    def digest(path):
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()

    return dict(source=str(source.relative_to(ROOT)), source_attempts=attempts,
                source_checkpoint_sha256=digest(source),
                source_policy_sha256=digest(source.with_name(f"model_{attempts}.pt")),
                source_pool_sha256=digest(source.with_name(f"pool_{attempts}.json")),
                source_elapsed_seconds=state["elapsed_seconds"])


def mine(args, settings, out, source=None):
    resume_path = out / "resume.pt"
    origin = None
    if resume_path.exists():
        saved = torch.load(resume_path, map_location="cpu", weights_only=False)
        if saved["settings"] != settings:
            raise ValueError(f"Checkpoint settings differ in {out}")
        if saved["attempts"] == settings["formula_budget"]:
            print(f"Completed run already present at {out}")
            return
        origin = saved.get("origin")
    elif source is not None:
        saved = torch.load(source, map_location="cpu", weights_only=False)
        expected = {k: v for k, v in settings.items() if k not in json.loads(CONTINUATION.read_text())}
        expected.update(formula_budget=settings["source_attempts"], checkpoints=json.loads(CONFIG.read_text())["checkpoints"])
        recorded = dict(saved["settings"])
        if settings["method"] != "M5":
            recorded.pop("pair_reward_floor", None)
            recorded.pop("pair_output_cache", None)
        if recorded != expected or saved["attempts"] != settings["source_attempts"]:
            raise ValueError(f"Source checkpoint has different settings or an incomplete budget: {source}")
        origin = checkpoint_origin(source, saved)
    else:
        saved = None

    device = torch.device("cuda")
    seed = settings["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    market = settings["markets"][args.market]
    provider = (args.data / market["provider"]).resolve()
    data = StockData(args.market, market["start"], settings["mining_end"], device=device,
                     qlib_path=str(provider))
    close = Feature(FeatureType.CLOSE)
    target = Ref(close, -settings["label_days"]) / close - 1
    pool = AlphaPoolGFN(settings["pool_capacity"], data, target, purge_days=settings["label_days"])
    backbone = SequenceEncoder(len(FEATURES) + len(OPERATORS) + len(DELTA_TIMES) + len(CONSTANTS),
                               settings["encoder"])
    method = args.method
    if method == "M5":
        from alpha_gfn.pairs import make_pair_study
        env, backbone = make_pair_study(pool, backbone, settings, method, device, target)
        attempts_per_trajectory = 2
    else:
        env = StudyEnv(pool, backbone, settings, method, device)
        attempts_per_trajectory = 1

    loss_fn, optimizer = build_policy(backbone, env, settings)
    sampler = Sampler(estimator=loss_fn.pf)
    replay = None
    if method == "M3":
        from alpha_gfn.replay import ReplayBuffer
        replay = ReplayBuffer(settings)
    attempts, elapsed_before = 0, 0.0
    pending, losses, replay_history = [], [], []
    if saved is not None:
        loss_fn.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        for name, value in saved["pool"].items():
            if name in {"values", "embeddings"}:
                value = [v.to(device) if v is not None else None for v in value]
            setattr(pool, name, value)
        attempts, elapsed_before = saved["attempts"], saved["elapsed_seconds"]
        pending, losses, replay_history = saved["pending"], saved["losses"], saved["replay_history"]
        env.rows = saved["rows"]
        if replay is not None:
            replay.entries.extend(saved["replay"])
        if attempts_per_trajectory == 2:
            env.restore_pairs(saved["pairs"], saved["pair_history"], saved["pair_cache"])
        random.setstate(saved["random"])
        np.random.set_state(saved["numpy"])
        torch.set_rng_state(saved["torch"])
        torch.cuda.set_rng_state(saved["cuda"], device)
        print(f"Resuming at {attempts} formula attempts")

    write_json(out / "config.json", settings)
    if origin is not None:
        decay = 1 - origin["source_attempts"] / settings["formula_budget"]
        origin.update(schedule=settings["schedule"],
                      first_ssl_weight=settings["ssl_weight"] * decay,
                      first_novelty_weight=settings["nov_weight"] * decay)
        write_json(out / "continuation.json", origin)
    stopping = False

    def request_stop(signum, _):
        nonlocal stopping
        stopping = True
        print(f"Received signal {signum}. Saving after the current trajectory.", flush=True)

    signal.signal(signal.SIGUSR1, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    started = time.perf_counter()
    budget = settings["formula_budget"]
    update_freq = settings["update_freq"]
    while attempts < budget:
        decay = 1 - attempts / budget
        env.ssl_weight = settings["ssl_weight"] * decay
        env.nov_weight = settings["nov_weight"] * decay
        with torch.no_grad():
            trajectory = sampler.sample_trajectories(env, n_trajectories=1, save_logprobs=False)
        trace = pack(trajectory)
        if replay is not None:
            replay.attach(trace, env.last_candidate)
        pending.append(trace)
        attempts += attempts_per_trajectory
        if attempts % update_freq == 0:
            batch = pending
            if replay is not None:
                batch, diagnostic = replay.batch(env, pending)
                replay_history.append(dict(attempts=attempts, **diagnostic))
            loss = batch_loss(env, loss_fn, batch)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite trajectory balance loss at attempt {attempts}")
            (loss * len(batch)).backward()
            optimizer.step()
            optimizer.zero_grad()
            losses.append(dict(attempts=attempts, loss=loss.item(), batch_size=len(batch)))
            pending = []
        periodic = origin is not None and attempts % settings["resume_interval"] == 0
        if attempts in settings["checkpoints"] or periodic or stopping:
            torch.cuda.synchronize()
            elapsed = elapsed_before + time.perf_counter() - started
            summary = metrics(attempts, elapsed, env, losses, replay_history)
            if origin is not None:
                summary["continuation_seconds"] = elapsed - origin["source_elapsed_seconds"]
            if attempts in settings["checkpoints"]:
                pool_data = pool.to_dict()
                if attempts_per_trajectory == 2:
                    pool_data.update(env.pool_metadata())
                write_json(out / f"pool_{attempts}.json", pool_data)
                write_torch(out / f"model_{attempts}.pt", loss_fn.state_dict())
                write_json(out / f"mining_{attempts}.json", summary)
            payload = dict(settings=settings, attempts=attempts, elapsed_seconds=elapsed,
                           model=loss_fn.state_dict(), optimizer=optimizer.state_dict(),
                           pool={key: getattr(pool, key) for key in POOL_FIELDS},
                           pending=pending, losses=losses, rows=env.rows, replay_history=replay_history,
                           replay=list(replay.entries) if replay is not None else None,
                           random=random.getstate(), numpy=np.random.get_state(),
                           torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state(device), origin=origin)
            if attempts_per_trajectory == 2:
                write_json(out / "pairs.json", env.pair_history)
                payload.update(pairs=env.pairs, pair_history=env.pair_history, pair_cache=env.cache)
            write_json(out / "candidates.json", env.rows)
            write_torch(resume_path, payload)
            print(json.dumps({key: value for key, value in summary.items() if key not in {"losses", "replay"}}))
            if stopping and attempts < budget:
                raise SystemExit(75)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("market")
    parser.add_argument("method")
    parser.add_argument("--data", type=Path, default=ROOT.parent / "market-data")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--continuation", action="store_true", help="Extend the completed 1,000-attempt run.")
    args = parser.parse_args()
    settings = json.loads(CONFIG.read_text())
    if args.market not in settings["markets"] or args.method not in settings["methods"]:
        parser.error("Unknown market or method")
    settings.update(market=args.market, method=args.method)
    if args.method != "M5":
        settings.pop("pair_reward_floor")
        settings.pop("pair_output_cache")
    if args.smoke:
        settings.update(formula_budget=16, checkpoints=[8, 16], update_freq=8)
        if args.method == "M5":
            settings.update(formula_budget=64, checkpoints=[32, 64])
    root = "extensions-smoke" if args.smoke else "extensions"
    source = None
    if args.continuation:
        if args.smoke:
            parser.error("The continuation starts from a completed full run")
        settings.update(json.loads(CONTINUATION.read_text()))
        root = "extensions-10000"
        source = ROOT / "checkpoints/extensions" / args.market / args.method / "resume.pt"
    out = ROOT / "checkpoints" / root / args.market / args.method
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".run.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        mine(args, settings, out, source=source)


if __name__ == "__main__":
    main()
