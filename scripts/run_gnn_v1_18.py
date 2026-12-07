"""Prepare, train and evaluate V1.18 on a 4 GB GPU."""
import argparse
from collections import deque
import json
import os
from pathlib import Path
import random
import sys
from time import perf_counter
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qv_sim.gnn_feeder.data import Scenario, atomic_json


def frame_range(value):
    start, stop = map(int, value.split(":"))
    if not 0 <= start < stop <= 720:
        raise argparse.ArgumentTypeError("Use START:STOP within 0:720.")
    return list(range(start, stop))


def setup_torch(device, seed):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Install a CUDA PyTorch wheel or use --device cpu.")
    return torch, torch.device(device)


def save_checkpoint(torch, path, model, optimizer, epoch, score, scenario, splits):
    temporary = path.with_suffix(".tmp")
    torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), epoch=epoch,
                    validation_reward=score, fingerprint=scenario.fingerprint, splits=splits,
                    config=scenario.config, architecture=dict(node_features=45, hidden=32)), temporary)
    os.replace(temporary, path)


def feedback(history, delay):
    return history[-delay] if len(history) >= delay else {}


def decide(scenario, frame, index, model, device, history, args, sample=False):
    import torch
    from qv_sim.gnn_feeder.model import tensors, policy_orders
    from qv_sim.gnn_feeder.decoder import decode, cts_scores
    previous = feedback(history, args.feedback_delay)
    started = perf_counter()
    if model is None:
        scores, order, rankings = cts_scores(frame, scenario.rate_model)
        log_probability = None
    else:
        logits = model(*tensors(frame, previous, device, args.feedback_delay))
        order, rankings, log_probability = policy_orders(logits, sample)
        scores = logits.detach().cpu().numpy()
        if device.type == "cuda":
            torch.cuda.synchronize()
    inference_seconds = perf_counter() - started
    # Two directed message rounds plus request/ack bytes, payload only.
    message_bytes = int(2 * frame["edges"].shape[1] * (32 * 4 + 24) + len(scores) * (25 * 4 + 48))
    simulated_network_seconds = (args.network_latency_ms + args.switching_ms) / 1000 + message_bytes * 8 / (args.link_mbps * 1e6)
    remaining = max(0, 10 - inference_seconds - simulated_network_seconds)
    execution = scenario.config["execution"]
    actions, timed_out = decode(frame, scores, order, rankings, seconds=remaining,
                               passes=execution["refinement_passes"],
                               protection_limit=1 - execution["epfd_budget_margin_fraction"])
    decision_seconds = perf_counter() - started + simulated_network_seconds
    if decision_seconds >= 10:
        actions[:] = 24
    # Last acknowledged state provides switching accounting independently of observation delay.
    last = history[-1] if history else {}
    metrics, state = scenario.evaluate(index, frame, actions, decision_seconds, last)
    metrics.update(inference_seconds=inference_seconds, decision_seconds=decision_seconds,
                   simulated_network_seconds=simulated_network_seconds,
                   message_bytes=message_bytes, timed_out=timed_out or decision_seconds >= 10)
    return actions, metrics, state, log_probability


def sequence(scenario, indices, model, device, args, destination=None):
    import torch
    history = deque(maxlen=max(1, args.feedback_delay))
    rows = []
    if model is not None:
        model.eval()
    with torch.no_grad():
        for index in indices:
            frame = scenario.load(index)
            actions, metrics, state, _ = decide(scenario, frame, index, model, device, history, args)
            history.append(state)
            metrics["actions"] = actions.tolist()
            frozen = scenario.data["frames"][index]
            metrics["baseline_failed"] = frozen["failed"]
            metrics["cts_failed"] = frozen["cts_failed"]
            metrics["baseline_delivered_gbps"] = frozen["delivered"]
            metrics["cts_delivered_gbps"] = frozen["cts_delivered"]
            rows.append(metrics)
            if destination:
                atomic_json(destination / f"frame_{index:03d}.json", metrics)
            if (index - indices[0]) % 20 == 0:
                print(f"frame {index}: unavailable={metrics['unavailability']:.4f}, satisfaction={metrics['satisfaction']:.4f}", flush=True)
    return rows


def summarize(rows):
    reference = sum(r["reference_links"] for r in rows)
    active = sum(r["active"] for r in rows)
    offered = sum(sum(r["offered_gbps"]) for r in rows)
    seconds = [r["decision_seconds"] for r in rows]
    return dict(frames=len(rows), failure_rate=sum(r["failed"] for r in rows) / active if active else None,
                fixed_reference_unavailability=sum(r["failed"] + r["suspended"] for r in rows) / reference,
                transmission_fraction=active / reference,
                satisfaction=sum(sum(r["delivered_gbps"]) for r in rows) / offered if offered else None,
                baseline_satisfaction=sum(sum(r["baseline_delivered_gbps"]) for r in rows) / offered if offered else None,
                cts_satisfaction=sum(sum(r["cts_delivered_gbps"]) for r in rows) / offered if offered else None,
                baseline_failure_rate=sum(r["baseline_failed"] for r in rows) / reference,
                cts_failure_rate=sum(r["cts_failed"] for r in rows) / reference,
                epfd_exceeded_frames=sum(r["epfd_peak_ratio"] > 1 for r in rows),
                epfd_peak_ratio=max(r["epfd_peak_ratio"] for r in rows),
                decision_seconds_p50_p95_max=np.percentile(seconds, [50, 95, 100]).tolist(),
                missed_deadlines=sum(r["timed_out"] for r in rows),
                message_bytes=sum(r["message_bytes"] for r in rows),
                mean_reward=float(np.mean([r["reward"] for r in rows]))


def train(scenario, args):
    import torch.nn.functional as functional
    from qv_sim.gnn_feeder.model import FeederGNN, tensors
    torch, device = setup_torch(args.device, args.seed)
    train_ids, val_ids, test_ids = frame_range(args.train_frames), frame_range(args.val_frames), frame_range(args.test_frames)
    if train_ids[-1] + 61 > val_ids[0] or val_ids[-1] + 61 > test_ids[0]:
        raise ValueError("Time splits need at least 60 unused frames between train/validation/test.")
    splits = dict(train=train_ids, validation=val_ids, test=test_ids)
    destination = Path(args.output)
    destination.mkdir(parents=True, exist_ok=False)
    model = FeederGNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=scenario.config["training"]["learning_rate"])
    best = -float("inf")
    baseline = 0.
    atomic_json(destination / "splits.json", splits)
    log = []
    for epoch in range(args.warmup_epochs + args.epochs):
        model.train()
        history = deque(maxlen=args.feedback_delay)
        losses = []
        for index in train_ids:
            frame = scenario.load(index)
            optimizer.zero_grad(set_to_none=True)
            if epoch < args.warmup_epochs:
                logits = model(*tensors(frame, feedback(history, args.feedback_delay), device, args.feedback_delay))
                channels = torch.logsumexp(logits[:, :24].reshape(-1, 8, 3), dim=2)
                target = torch.as_tensor(frame["teacher"], dtype=torch.long, device=device)
                loss = functional.cross_entropy(channels, target)
                history.append({sid: (int(channel) * 3, 0.) for sid, channel in zip(frame["ids"], frame["teacher"])})
            else:
                _, metrics, state, log_probability = decide(scenario, frame, index, model, device, history, args, sample=True)
                reward = metrics["reward"]
                advantage = reward - baseline
                baseline = .95 * baseline + .05 * reward
                loss = -advantage * log_probability / len(frame["ids"])
                history.append(state)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), scenario.config["training"]["gradient_clip_norm"])
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        validation = summarize(sequence(scenario, val_ids, model, device, args))
        score = validation["mean_reward"]
        item = dict(epoch=epoch, phase="warmup" if epoch < args.warmup_epochs else "policy",
                    loss=float(np.mean(losses)), validation=validation)
        log.append(item)
        atomic_json(destination / "training.json", log)
        save_checkpoint(torch, destination / "last.pt", model, optimizer, epoch, score, scenario, splits)
        # Keep the best validation model from policy training; warmup is initialization.
        if epoch >= args.warmup_epochs and score > best:
            best = score
            save_checkpoint(torch, destination / "best.pt", model, optimizer, epoch, score, scenario, splits)
        print(json.dumps(item), flush=True)


def evaluate(scenario, args):
    from qv_sim.gnn_feeder.model import FeederGNN
    from qv_sim.gnn_feeder.report import write_report
    torch, device = setup_torch(args.device, args.seed)
    model = None
    overlap = False
    indices = frame_range(args.frames)
    if args.method == "gnn":
        if not args.checkpoint:
            raise ValueError("--checkpoint is required for GNN evaluation.")
        checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
        if checkpoint["fingerprint"] != scenario.fingerprint:
            raise ValueError("Checkpoint and prepared scenario fingerprints differ.")
        overlap = bool(set(indices) & (set(checkpoint["splits"]["train"]) | set(checkpoint["splits"]["validation"])))
        if overlap and not args.allow_training_overlap:
            raise ValueError("Requested frames overlap training/validation. Use a held-out range or explicitly pass --allow-training-overlap for diagnostic replay.")
        model = FeederGNN(**checkpoint["architecture"]).to(device)
        model.load_state_dict(checkpoint["model"])
    destination = Path(args.output)
    destination.mkdir(parents=True, exist_ok=False)
    rows = sequence(scenario, indices, model, device, args, destination)
    summary = summarize(rows)
    summary.update(method=args.method, diagnostic_training_overlap=overlap,
                   device=str(device), fingerprint=scenario.fingerprint,
                   feedback_delay_slots=args.feedback_delay,
                   simulation_note="cached geometry graph; simulated shared reservations; measured desktop inference and decoder; modeled communication delay")
    atomic_json(destination / "summary.json", summary)
    atomic_json(destination / "replay.json", rows)
    write_report(destination, rows, summary)
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "train", "evaluate"])
    parser.add_argument("--config", type=Path, default=ROOT / "experiments/feeder_v1_18/algorithm_config.json")
    parser.add_argument("--cache", type=Path, default=ROOT / ".cache/gnn_v1_18")
    parser.add_argument("--frames", default="600:720")
    parser.add_argument("--train-frames", default="0:360")
    parser.add_argument("--val-frames", default="420:540")
    parser.add_argument("--test-frames", default="600:720")
    parser.add_argument("--warmup-epochs", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--method", choices=["gnn", "cts-protected"], default="gnn")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--feedback-delay", type=int, default=1)
    parser.add_argument("--network-latency-ms", type=float, default=20)
    parser.add_argument("--switching-ms", type=float, default=0)
    parser.add_argument("--link-mbps", type=float, default=100)
    parser.add_argument("--seed", type=int, default=20261207)
    parser.add_argument("--allow-training-overlap", action="store_true")
    args = parser.parse_args()
    if args.output is None:
        args.output = ROOT / ("models/gnn_v1_18" if args.command == "train" else "results/feeder_v1_18")
    if args.feedback_delay < 1 or args.link_mbps <= 0 or args.network_latency_ms < 0 or args.switching_ms < 0 or args.epochs < 1 or args.warmup_epochs < 0:
        parser.error("Invalid feedback, communication or training parameters.")
    config = json.loads(args.config.read_text(encoding="utf-8-sig"))
    if config["scenario"]["power_fractions"] != [1., .5, .25] or config["scenario"]["action_count"] != 25:
        parser.error("This implementation requires the configured 25-action space.")
    scenario_constants = config["scenario"]
    if (scenario_constants["maximum_power_dbw"] != 12 or scenario_constants["bandwidth_hz"] != 100000000
            or scenario_constants["slot_seconds"] != 10 or scenario_constants["channels"] != 8):
        parser.error("Power, bandwidth, slot duration and channels must match the frozen V1.17 model.")
    if config["gnn"]["hidden_dimension"] != 32 or config["gnn"]["message_passing_layers"] != 2:
        parser.error("This implementation uses the 2-layer 32-hidden architecture.")
    if not 0 <= config["execution"]["epfd_budget_margin_fraction"] < 1:
        parser.error("EPFD budget margin must be between zero and one.")
    scenario = Scenario(config, args.cache)
    if args.command == "prepare":
        for index in frame_range(args.frames):
            scenario.prepare(index)
            print(f"prepared {index}", flush=True)
    elif args.command == "train":
        train(scenario, args)
    else:
        evaluate(scenario, args)


if __name__ == "__main__":
    main()
