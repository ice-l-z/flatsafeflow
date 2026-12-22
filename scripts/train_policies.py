"""Single-seed Part 3B pilot training (train/validation only, never test or T3)."""
from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import argparse
import copy
import json
import math
from pathlib import Path
import random
import sys
import time

# Register both native DLL directories before importing torch or pybullet.
if os.name == "nt":
    _root = Path(sys.executable).parent
    for _subdir in ("Library/bin", "Lib/site-packages/torch/lib"):
        _dll_dir = _root / _subdir
        if _dll_dir.is_dir():
            os.add_dll_directory(str(_dll_dir))
    # Also support non-conda Python installations where torch is on sys.path.
    try:
        import importlib.util
        _torch_spec = importlib.util.find_spec("torch")
        if _torch_spec is not None and _torch_spec.submodule_search_locations:
            _torch_lib = Path(next(iter(_torch_spec.submodule_search_locations))) / "lib"
            if _torch_lib.is_dir():
                os.add_dll_directory(str(_torch_lib))
    except (ImportError, AttributeError, StopIteration):
        pass

import numpy as np
import torch  # Must precede pybullet (which is not needed by this trainer).

from flatsafeflow.env.scenarios import assert_seed_split
from flatsafeflow.math.bernstein import BernsteinManifold
from flatsafeflow.models.flow_policy import ConditionalFlowPolicy


GROUPS = ("bernstein_whitened", "bernstein_unwhitened", "waypoints",
          "bernstein_whitened_lam001")
NATIVE_COORD_SPACE = {
    "bernstein_whitened": "whitened_bernstein",
    "bernstein_whitened_lam001": "whitened_bernstein",
    "bernstein_unwhitened": "euclidean_bernstein",
    "waypoints": "waypoints",
}
TIER_NAMES = {0: "T1_StaticClutter", 1: "T2_DynamicCrossing",
              2: "T4_NarrowDynamicSlalom"}
VRAM_LIMIT_MB = 6144.0


def _group_config(group: str, lambda_snap: float) -> dict:
    if group not in GROUPS:
        raise ValueError(f"unknown model group {group!r}")
    lam = 0.01 if group == "bernstein_whitened_lam001" else float(lambda_snap)
    return {
        "action_mode": "waypoints" if group == "waypoints" else "bernstein",
        "use_snap_whitening": group in ("bernstein_whitened", "bernstein_whitened_lam001"),
        "lambda_snap": lam,
        "horizon": 1.6,
        "ego_dim": 16,
        "obs_dim": 9,
        "d_model": 192,
        "nhead": 4,
        "num_layers": 2,
        "hidden_dim": 256,
        "num_blocks": 4,
        "norm_mode": "isotropic",  # Replaced with the CLI value at construction.
    }


def _load_split(path: Path, split: str) -> dict[str, np.ndarray]:
    """Load only the named split and reject every out-of-range or OOD sample."""
    if not path.is_file():
        raise FileNotFoundError(f"{split} dataset does not exist: {path}")
    with np.load(path, allow_pickle=False) as archive:
        required = {"ego_state", "obs_tokens", "z_expert", "waypoints_expert",
                    "tier_id", "seed"}
        missing = required - set(archive.files)
        if missing:
            raise ValueError(f"{path}: missing arrays {sorted(missing)}")
        arrays = {key: np.array(archive[key], copy=True) for key in required}
    n = len(arrays["seed"])
    if n == 0 or arrays["seed"].ndim != 1:
        raise ValueError(f"{path}: dataset must contain scalar seeds and be nonempty")
    for key, shape in (("ego_state", (n, 16)), ("obs_tokens", (n, 10, 9)),
                       ("z_expert", (n, 5, 3)), ("waypoints_expert", (n, 5, 3)),
                       ("tier_id", (n,))):
        if arrays[key].shape != shape:
            raise ValueError(f"{path}: {key} has shape {arrays[key].shape}, expected {shape}")
        if not np.all(np.isfinite(arrays[key])):
            raise ValueError(f"{path}: non-finite values in {key}")
    seeds = arrays["seed"]
    if not np.issubdtype(seeds.dtype, np.integer):
        raise ValueError(f"{path}: seeds must have integer dtype")
    if not np.all((seeds >= 0) & (seeds < 9000)):
        raise ValueError(f"{path}: leakage guard rejected seeds outside train/val ranges")
    if np.any((seeds >= 10000) & (seeds < 20000)):
        raise AssertionError("test leakage detected")
    if np.any((seeds >= 9000) & (seeds < 10000)):
        raise ValueError(f"{path}: seeds [9000, 10000) are not an allowed pilot split")
    for seed in np.unique(seeds):
        assert_seed_split(int(seed), split)
    # Tier 3 is reserved for T3_OOD_DenseWind and is forbidden in this pilot.
    if np.any((arrays["tier_id"] < 0) | (arrays["tier_id"] > 2)):
        raise AssertionError("T3_OOD_DenseWind or unknown tier sample detected")
    if set(arrays["tier_id"].tolist()) - set(TIER_NAMES):
        raise AssertionError("tier_id contains an unapproved tier")
    return arrays


def _json_safe(value):
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        value = float(value)
        if not math.isfinite(value):
            raise ValueError(f"refusing to serialize non-finite metric: {value}")
        return value
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    return value


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(_json_safe(payload), indent=2, allow_nan=False) + "\n"
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def _cuda_preflight(device: torch.device) -> dict:
    if device.type != "cuda":
        return {"requested_device": str(device), "cuda_checked": False}
    if not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but CUDA is unavailable")
    if device.index is None:
        device = torch.device("cuda:0")
    name = torch.cuda.get_device_name(device)
    normalized = name.lower().replace(" ", "")
    if "5060" not in normalized or "rtx" not in normalized:
        raise RuntimeError(f"pilot requires an RTX 5060 GPU, found {name!r}")
    total_mb = torch.cuda.get_device_properties(device).total_memory / (1024.0 ** 2)
    if not 7000.0 <= total_mb <= 9500.0:
        raise RuntimeError(f"RTX 5060 must have approximately 8 GB VRAM; found {total_mb:.1f} MB")
    free_mb, _ = torch.cuda.mem_get_info(device)
    if free_mb / (1024.0 ** 2) < 1024.0:
        raise RuntimeError("less than 1024 MB free CUDA VRAM before pilot training")
    return {"requested_device": str(device), "cuda_checked": True,
            "gpu_name": name, "gpu_total_vram_mb": total_mb}


def _peak_vram_mb(device: torch.device) -> float:
    if device.type != "cuda":
        return 0.0
    torch.cuda.synchronize(device)
    peak = float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 2)
    if not peak < VRAM_LIMIT_MB:
        raise RuntimeError(f"peak VRAM {peak:.2f} MB is not strictly below {VRAM_LIMIT_MB:.0f} MB")
    reserved = float(torch.cuda.max_memory_reserved(device)) / (1024.0 ** 2)
    if not reserved < VRAM_LIMIT_MB:
        raise RuntimeError(f"peak reserved VRAM {reserved:.2f} MB is not strictly below "
                           f"{VRAM_LIMIT_MB:.0f} MB")
    return peak


def _seed_everything(seed: int, device: torch.device) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)


def _fitted_rng(device: torch.device, seed: int) -> torch.Generator:
    return torch.Generator(device=device).manual_seed(seed)


def _fixed_validation_order(n: int, batch_size: int, seed: int, device: torch.device) -> list[torch.Tensor]:
    generator = _fitted_rng(device, seed + 104729)
    order = torch.randperm(n, device=device, generator=generator)
    return [order[i:i + batch_size] for i in range(0, n, batch_size)]


def _validation_loss(policy, ego, tokens, targets, batches, seed, device) -> float:
    policy.eval()
    total, count = 0.0, 0
    context = torch.random.fork_rng(devices=[device] if device.type == "cuda" else [])
    with context, torch.no_grad():
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
        for indices in batches:
            loss, _ = policy.compute_loss(
                ego[indices], tokens[indices], targets[indices],
                time_sampling="logit_normal", endpoint_weight=0.02)
            total += float(loss) * indices.numel()
            count += indices.numel()
    return total / max(count, 1)


@torch.no_grad()
def _physical_metrics(policy, ego, tokens, targets, native_coord_space: str,
                      device: torch.device, seed: int,
                      waypoints_expert: torch.Tensor | None = None) -> dict:
    """Compute physical-space validation metrics using recovered exact expert anchors."""
    policy.eval()
    generator = _fitted_rng(device, seed + 15485863)
    manifold = BernsteinManifold(horizon=1.6, n_eval=41)
    T = manifold.horizon
    squared_error, terminal_squared, free_proxy_list = [], [], []
    qzz = torch.as_tensor(manifold._Q_zz_exact, dtype=torch.float64, device=device)

    all_preds = []
    for start in range(0, targets.shape[0], 512):
        stop = min(start + 512, targets.shape[0])
        actions = policy.sample_actions(
            ego[start:stop], tokens[start:stop], num_samples=1, num_steps=4,
            noise_scale=0.0, generator=generator, structured_noise=True)
        points = actions[:, 0].to(torch.float64)
        expected = targets[start:stop].to(torch.float64)
        squared_error.append(torch.sum((points - expected) ** 2, dim=(1, 2)))
        terminal_squared.append(torch.sum((points[:, -1] - expected[:, -1]) ** 2, dim=1))
        if native_coord_space in ("whitened_bernstein", "euclidean_bernstein"):
            flat = points.reshape(points.shape[0], 15)
            free_proxy_list.append(torch.einsum("bi,ij,bj->b", flat, qzz, flat))
            all_preds.append(points.cpu().numpy())

    metrics = {
        "val_action_rmse_m": math.sqrt(float(torch.cat(squared_error).mean())),
        "val_terminal_rmse_m": math.sqrt(float(torch.cat(terminal_squared).mean())),
    }
    if free_proxy_list:
        metrics["val_free_control_snap_proxy"] = float(torch.cat(free_proxy_list).mean())
    if all_preds and waypoints_expert is not None:
        from flatsafeflow.math.bernstein import _basis_derivative
        z_pred = np.concatenate(all_preds, axis=0)
        z_exp = targets.cpu().numpy().astype(np.float64)
        wp_exp = waypoints_expert.cpu().numpy().astype(np.float64)
        wp_t = np.array([0.32, 0.64, 0.96, 1.28, 1.60], dtype=np.float64)
        B_wp = np.stack([_basis_derivative(7, float(t) / T, 0) for t in wp_t])
        pinv_anc = np.linalg.pinv(B_wp[:, :3])
        rhs = wp_exp - np.einsum("ti,nic->ntc", B_wp[:, 3:], z_exp)
        C_anc = np.einsum("at,ntc->nac", pinv_anc, rhs)
        dz = z_pred - z_exp
        B_032 = _basis_derivative(7, 0.32 / T, 0)[3:]
        B_040 = _basis_derivative(7, 0.40 / T, 0)[3:]
        B_160 = _basis_derivative(7, 1.60 / T, 0)[3:]
        B_j0 = (_basis_derivative(7, 0.0, 3) / (T ** 3))[3:]
        quad_B = manifold._quad_B
        quad_w = 0.5 * T * manifold._quad_weights

        def _batch_snap(C_full):
            sn = np.einsum("qi,nic->nqc", quad_B, C_full)
            return np.einsum("q,nqc->n", quad_w, sn * sn)

        snap_pred = _batch_snap(np.concatenate([C_anc, z_pred], axis=1))
        snap_exp = _batch_snap(np.concatenate([C_anc, z_exp], axis=1))
        snap_err = _batch_snap(np.concatenate([np.zeros_like(C_anc), dz], axis=1))
        metrics.update({
            "val_rmse_032_m": float(math.sqrt(np.mean(np.sum(np.einsum("i,nic->nc", B_032, dz) ** 2, axis=1)))),
            "val_rmse_040_m": float(math.sqrt(np.mean(np.sum(np.einsum("i,nic->nc", B_040, dz) ** 2, axis=1)))),
            "val_rmse_160_m": float(math.sqrt(np.mean(np.sum(np.einsum("i,nic->nc", B_160, dz) ** 2, axis=1)))),
            "val_jerk0_rmse": float(math.sqrt(np.mean(np.sum(np.einsum("i,nic->nc", B_j0, dz) ** 2, axis=1)))),
            "val_full_snap_energy_mean": float(np.mean(snap_pred)),
            "val_error_snap_energy_mean": float(np.mean(snap_err)),
            "val_expert_full_snap_energy_mean": float(np.mean(snap_exp)),
        })
    return metrics


def _new_policy(group: str, norm_mode: str, lambda_snap: float, device: torch.device):
    kwargs = _group_config(group, lambda_snap)
    kwargs["norm_mode"] = norm_mode
    return ConditionalFlowPolicy(**kwargs).to(device)


@torch.no_grad()
def _verify_round_trip(policy, checkpoint_path: Path, ego, tokens, seed: int,
                       device: torch.device) -> dict:
    """Reload a fresh policy and compare checkpoint and deterministic predictions."""
    saved = torch.load(checkpoint_path, map_location=device, weights_only=True)
    reloaded = _new_policy(saved["model_group"], saved["norm_mode"],
                           saved["lambda_snap"], device)
    reloaded.load_state_dict(saved["model_state_dict"], strict=True)
    policy.eval()
    reloaded.eval()
    n = min(8, ego.shape[0])
    ego_b, tokens_b = ego[:n], tokens[:n]
    generator_a = _fitted_rng(device, seed + 32452843)
    generator_b = _fitted_rng(device, seed + 32452843)
    before = policy.sample_actions(ego_b, tokens_b, num_samples=2, num_steps=4,
                                   noise_scale=0.0, generator=generator_a)
    after = reloaded.sample_actions(ego_b, tokens_b, num_samples=2, num_steps=4,
                                    noise_scale=0.0, generator=generator_b)
    max_abs = float(torch.max(torch.abs(before - after)))
    if not torch.allclose(before, after, rtol=1e-6, atol=1e-7):
        raise AssertionError(f"checkpoint round-trip mismatch: max_abs={max_abs}")
    return {"checkpoint_path": str(checkpoint_path), "passed": True,
            "max_abs_action_difference": max_abs, "n_states": n,
            "num_samples": 2, "num_steps": 4, "noise_scale": 0.0,
            "peak_vram_mb": _peak_vram_mb(device)}


def train_one(args, group: str, seed: int, train: dict[str, np.ndarray],
              val: dict[str, np.ndarray], device: torch.device) -> dict:
    if not 0 <= seed < 5000:
        raise ValueError(f"training seed {seed} is outside the allowed train range [0, 5000)")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.empty_cache()
    started = time.perf_counter()
    policy = _new_policy(group, args.norm_mode, args.lambda_snap, device)
    # fit_normalizer is deliberately called on TRAIN targets only.
    target_key = "waypoints_expert" if group == "waypoints" else "z_expert"
    policy.fit_normalizer(torch.as_tensor(train[target_key], dtype=torch.float32, device=device))
    train_ego = torch.as_tensor(train["ego_state"], dtype=torch.float32, device=device)
    train_tokens = torch.as_tensor(train["obs_tokens"], dtype=torch.float32, device=device)
    train_targets = torch.as_tensor(train[target_key], dtype=torch.float32, device=device)
    val_ego = torch.as_tensor(val["ego_state"], dtype=torch.float32, device=device)
    val_tokens = torch.as_tensor(val["obs_tokens"], dtype=torch.float32, device=device)
    val_targets = torch.as_tensor(val[target_key], dtype=torch.float32, device=device)
    for name, tensor in (("train_ego", train_ego), ("train_obs_tokens", train_tokens),
                         ("train_targets", train_targets), ("val_ego", val_ego),
                         ("val_obs_tokens", val_tokens), ("val_targets", val_targets)):
        if not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
    n_params = sum(p.numel() for p in policy.parameters())
    optimizer = torch.optim.AdamW(policy.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-5)
    generator = _fitted_rng(device, seed + 65537)
    val_batches = _fixed_validation_order(len(val_targets), args.batch_size, seed, device)
    best_loss, best_epoch, best_state = math.inf, 0, None
    history = []
    for epoch in range(1, args.epochs + 1):
        policy.train()
        order = torch.randperm(len(train_targets), device=device, generator=generator)
        train_total, train_count = 0.0, 0
        for start in range(0, len(order), args.batch_size):
            indices = order[start:start + args.batch_size]
            optimizer.zero_grad(set_to_none=True)
            loss, _ = policy.compute_loss(
                train_ego[indices], train_tokens[indices], train_targets[indices],
                time_sampling="logit_normal", endpoint_weight=0.02)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite training loss at epoch {epoch}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            optimizer.step()
            train_total += float(loss.detach()) * indices.numel()
            train_count += indices.numel()
        scheduler.step()
        val_loss = _validation_loss(policy, val_ego, val_tokens, val_targets,
                                    val_batches, seed, device)
        _peak_vram_mb(device)
        row = {"epoch": epoch, "train_loss": train_total / train_count,
               "val_loss": val_loss, "lr": float(optimizer.param_groups[0]["lr"]),
               "peak_vram_mb": _peak_vram_mb(device)}
        history.append(row)
        print(f"[{group} seed={seed}] epoch {epoch}/{args.epochs} "
              f"train={row['train_loss']:.6f} val={val_loss:.6f}", flush=True)
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            best_state = copy.deepcopy(policy.state_dict())
    if best_state is None:
        raise RuntimeError("training did not produce a best checkpoint")
    policy.load_state_dict(best_state, strict=True)
    policy.eval()
    checkpoint_dir = args.checkpoint_dir / group
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoint_dir / f"seed_{seed}.pt"
    round_trip = None
    val_wp = torch.as_tensor(val["waypoints_expert"], dtype=torch.float32, device=device)
    metrics = _physical_metrics(policy, val_ego, val_tokens, val_targets,
                                NATIVE_COORD_SPACE[group], device, seed,
                                waypoints_expert=val_wp)
    peak_vram_mb = _peak_vram_mb(device)
    train_time_s = time.perf_counter() - started
    checkpoint = {
        "model_group": group,
        "seed": int(seed),
        "model_kwargs": _group_config(group, args.lambda_snap) | {"norm_mode": args.norm_mode},
        "norm_mode": args.norm_mode,
        "lambda_snap": float(policy.lambda_snap),
        "n_params": int(n_params),
        "best_epoch": int(best_epoch),
        "best_val_loss": float(best_loss),
        "native_coord_space": NATIVE_COORD_SPACE[group],
        **metrics,
        "peak_vram_mb": peak_vram_mb,
        "train_time_s": float(train_time_s),
        "model_state_dict": best_state,
        "checkpoint_format_version": 1,
        "normalizer_fit_split": "train",
        "validation_split": "val",
    }
    torch.save(checkpoint, checkpoint_path)
    if args.smoke:
        # Verify the file that was actually written, including its state_dict.
        round_trip = _verify_round_trip(policy, checkpoint_path, val_ego, val_tokens,
                                        seed, device)
        print(f"[smoke] checkpoint round-trip PASSED: "
              f"max_abs={round_trip['max_abs_action_difference']:.3e}", flush=True)
    print(f"[{group} seed={seed}] best epoch={best_epoch} val_loss={best_loss:.6f} "
          f"action_rmse={metrics['val_action_rmse_m']:.6f} m "
          f"peak_vram={peak_vram_mb:.2f} MB -> {checkpoint_path}", flush=True)
    return {
        "model_group": group, "seed": int(seed),
        "model_kwargs": checkpoint["model_kwargs"],
        "norm_mode": args.norm_mode, "lambda_snap": checkpoint["lambda_snap"],
        "n_params": int(n_params), "best_epoch": int(best_epoch),
        "best_val_loss": float(best_loss), "native_coord_space": NATIVE_COORD_SPACE[group],
        **metrics, "peak_vram_mb": peak_vram_mb, "train_time_s": float(train_time_s),
        "checkpoint_path": str(checkpoint_path), "history": history,
        "checkpoint_round_trip": round_trip,
    }


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-data", type=Path, default=Path("data/train_dataset.npz"))
    parser.add_argument("--val-data", type=Path, default=Path("data/val_dataset.npz"))
    parser.add_argument("--groups", nargs="+", default=list(GROUPS[:3]), choices=GROUPS)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--norm-mode", choices=["isotropic", "per_dim", "auto"],
                        default="isotropic")
    parser.add_argument("--lambda-snap", type=float, default=1.0)
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints/pilot"))
    parser.add_argument("--summary-path", type=Path, default=Path("results/pilot/train_pilot_seed0.json"))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)
    if args.smoke:
        args.epochs = 2
        args.seeds = [0]
        args.checkpoint_dir = Path("checkpoints/smoke")
        args.summary_path = Path("results/pilot/smoke_train_summary.json")
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs and --batch-size must be positive")
    if args.lr <= 0.0 or args.weight_decay < 0.0 or args.lambda_snap < 0.0:
        parser.error("--lr must be positive; --weight-decay and --lambda-snap nonnegative")
    if any(seed < 0 or seed >= 5000 for seed in args.seeds):
        parser.error("--seeds must all be in the train range [0, 5000)")
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.groups)) != len(args.groups):
        parser.error("duplicate --groups or --seeds are not allowed")
    try:
        device = torch.device(args.device)
    except (RuntimeError, ValueError) as exc:
        parser.error(f"invalid --device: {exc}")
    if device.type not in ("cpu", "cuda"):
        parser.error("--device must be cpu or cuda")
    args.device = device
    return args


def main(argv=None) -> int:
    args = _parse_args(argv)
    torch.set_num_threads(1)
    device_info = _cuda_preflight(args.device)
    train = _load_split(args.train_data, "train")
    val = _load_split(args.val_data, "val")
    if np.intersect1d(np.unique(train["seed"]), np.unique(val["seed"])).size:
        raise AssertionError("train/validation seed overlap detected")
    print(f"Leakage guards passed: train={len(train['seed'])} samples, "
          f"val={len(val['seed'])} samples; zero test seeds; zero T3 samples.", flush=True)
    print(f"Device: {json.dumps(device_info)}", flush=True)
    results = []
    for group in args.groups:
        for seed in args.seeds:
            _seed_everything(seed, args.device)
            results.append(train_one(args, group, seed, train, val, args.device))
    summary = {
        "task": "Part 3B single-seed pilot training",
        "config": {
            "train_data": str(args.train_data), "val_data": str(args.val_data),
            "groups": args.groups, "seeds": args.seeds, "epochs": args.epochs,
            "batch_size": args.batch_size, "lr": args.lr,
            "weight_decay": args.weight_decay, "device": str(args.device),
            "norm_mode": args.norm_mode, "lambda_snap": args.lambda_snap,
            "checkpoint_dir": str(args.checkpoint_dir), "smoke": args.smoke,
        },
        "leakage_checks": {
            "passed": True, "test_seed_count": 0, "t3_ood_sample_count": 0,
            "normalizer_fit_on": "train_targets_only",
            "train_seed_range": [int(np.min(train["seed"])), int(np.max(train["seed"])) + 1],
            "val_seed_range": [int(np.min(val["seed"])), int(np.max(val["seed"])) + 1],
            "vram_limit_mb_strictly_less_than": VRAM_LIMIT_MB,
        },
        "device": device_info,
        "coordinate_space_warning": (
            "Native validation losses are not comparable across whitened_bernstein, "
            "euclidean_bernstein, and waypoints. Physical RMSE values are in meters. "
            "val_free_control_snap_proxy is z^T Q_zz_exact z only; true total snap "
            "requires world trajectory anchors."),
        "models": results,
    }
    _write_json(args.summary_path, summary)
    print(f"Wrote {args.summary_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
