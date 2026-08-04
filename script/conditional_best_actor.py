"""
Train a trajectory-conditioned actor that proposes hand designs.

Each episode samples a trajectory file (.npz) from a directory, encodes it
into a context vector (pretrained latent from train_latent.py, or a simple
18D stats feature), samples K candidate designs from the actor, evaluates
each with the inner-loop joint optimization + collision check, and updates
the actor mean with an L2 loss towards the best sampled action.

Expected data format
--------------------
Each .npz file should contain:
  - contact_points: (T, 2, 3) float  (or (T, >=2, 3); we take first 2)

Run
---
python conditional_best_actor.py \
  --traj_dir oakink_contact_tip \
  --gpu_ids 0 1 2 3 \
  --tree_struct 1-2-2 --mimic_arr 0101 \
  --episodes 5000 --k_samples 8 \
  --latent_ckpt contact_ae_model/ae_best_mlp_L512_z128_mix.pt \
  --actor_device cpu
"""

import os
import time
import math
import random
import argparse
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.multiprocessing as mp
from torch.utils.tensorboard import SummaryWriter

from ktree_rotbnt_offsetfix import (
    KinematicsTreeLearner,
    MIN_JOINT_ANGLE,
)
from script.motors import add_motor_arg, get_motor

from design_gen.finger_gen_offset import FingerGen
from script.script_utils import resolve_data_path
import train_latent

# -----------------------------
# Helpers: trajectory files
# -----------------------------

def discover_npz_files(root: str, recursive: bool = True) -> list[str]:
    root = os.path.expanduser(root)
    if os.path.isdir(root):
        out = []
        if recursive:
            for dp, _, fns in os.walk(root):
                for fn in fns:
                    if fn.endswith(".npz"):
                        out.append(os.path.join(dp, fn))
        else:
            out = [os.path.join(root, fn) for fn in os.listdir(root) if fn.endswith(".npz")]
        out.sort()
        return out
    raise FileNotFoundError(root)


def load_traj_npz(path: str) -> np.ndarray:
    """
    Returns:
      contact_points: (T,2,3) float32

    Edit this if your key differs.
    """
    d = np.load(path, allow_pickle=True)
    if "contact_points" not in d:
        raise KeyError(f"{path} missing 'contact_points'")
    cp = np.asarray(d["contact_points"])
    if cp.ndim != 3 or cp.shape[-1] != 3:
        raise ValueError(f"{path} invalid contact_points shape: {cp.shape}")
    cp = cp[:, :2, :].astype(np.float32, copy=False)
    return cp

def extract_obs_simple(contact_points: torch.Tensor) -> torch.Tensor:
    """
    contact_points: (T,2,3) torch
    Feature = [first(6), mean(6), std(6)] => 18 dims
    """
    first = contact_points[0].reshape(-1)          # (6,)
    mean  = contact_points.mean(dim=0).reshape(-1) # (6,)
    std   = contact_points.std(dim=0).reshape(-1)  # (6,)
    return torch.cat([first, mean, std], dim=0)


@dataclass
class LatentEncoderCfg:
    L: int
    z_dim: int
    model: str


class ContactLatentEncoder:
    """
    Wrapper around your AE from train_latent.py.

    Returns:
      ctx: (ctx_dim,) torch
    where ctx = [z, log(scale)] to preserve scale info.
    """
    def __init__(self, ckpt_path: str, device: str):
        self.device = torch.device(device)

        ckpt = torch.load(ckpt_path, map_location="cpu")
        if "state_dict" not in ckpt or "args" not in ckpt:
            raise ValueError(f"Unexpected ckpt format: {ckpt_path}")

        args = ckpt["args"]
        from types import SimpleNamespace
        ns = SimpleNamespace(**args)

        model = train_latent.make_model(ns)
        model.load_state_dict(ckpt["state_dict"], strict=True)
        model.to(self.device)
        model.eval()

        self.model = model
        self.cfg = LatentEncoderCfg(L=int(args["L"]), z_dim=int(args["z_dim"]), model=str(args["model"]))
        self._resample_traj = train_latent.resample_traj
        self._traj_scale = train_latent.traj_scale

    @torch.no_grad()
    def encode(self, contact_points_np: np.ndarray) -> torch.Tensor:
        cp = torch.from_numpy(contact_points_np).to(torch.float32)

        # origin shift
        cp = cp - cp[:1]
        cp = cp[:, :2, :]  # (T,2,3)

        # resample + scale normalize
        x = self._resample_traj(cp, L=self.cfg.L)        # (L,2,3)
        s = self._traj_scale(x).to(torch.float32)        # scalar
        x = (x / s).reshape(self.cfg.L, 6).contiguous()  # (L,6)

        xb = x.unsqueeze(0).to(self.device)  # (1,L,6)
        _xhat, z = self.model(xb)            # z: (1,z_dim)

        ctx = torch.cat([z.squeeze(0), torch.log(s).to(self.device).view(1)], dim=0)  # (z_dim+1,)
        return ctx


# -----------------------------
# Action decoding (MATCHES your parallel_cem.py)
# -----------------------------

def decode_and_apply_action(model: KinematicsTreeLearner, a: torch.Tensor) -> torch.Tensor:
    """
    Layout:
      [link_lengths(T), joint_orient(T*6), mimic_offset(Jm), mimic_nonmajor_offset(Jm), mimic_k_res(Jm), init_joint_angles(T)]
    """
    assert a.ndim == 2 and a.shape[0] == 1, f"error a.shape: {a.shape}"
    device = model.device

    total_joints = int(np.sum(model.joint_list))
    Jm = total_joints - 1

    a = a.squeeze(0)
    k = 0
    raw_ll = a[k:k+total_joints]; k += total_joints
    raw_ori = a[k:k+total_joints*6]; k += total_joints*6
    raw_off = a[k:k+Jm]; k += Jm
    raw_nonmajor_off = a[k:k+Jm]; k += Jm
    raw_krs = a[k:k+Jm]; k += Jm
    raw_init = a[k:k+total_joints]; k += total_joints
    assert k == a.numel(), (k, a.numel())

    # Bounds come from the model's actuator profile, so a link can always
    # physically host the servo the design is being generated for.
    min_link, max_link = model.min_link_length, model.max_link_length
    link_lengths = min_link + (max_link - min_link) * torch.sigmoid(raw_ll)
    joint_orient = raw_ori.view(total_joints, 6)
    mimic_offset = torch.clamp(raw_off, -3.14159, 3.14159)
    mimic_k_res  = torch.clamp(raw_krs, 0.0, 10.0)
    mimic_nonmajor_offset = torch.clamp(raw_nonmajor_off, -3.14159, 3.14159)

    alt = (1 - 2 * (torch.arange(total_joints, device=device) % 2)).to(raw_init.dtype)  # [+1,-1,...]
    base = alt * MIN_JOINT_ANGLE
    delta = (2.0 * MIN_JOINT_ANGLE) * torch.tanh(raw_init).to(device)
    init_joint_angles = (base + delta).clamp(-3.14159, 3.14159)

    with torch.no_grad():
        model.pre_link_lengths.data.fill_(float(MIN_LINK_LENGTH))
        model.link_lengths.data.copy_(link_lengths.to(device))
        model.joint_orientations.data.copy_(joint_orient.to(device))
        if model.is_mimic:
            model.mimic_offset.data.copy_(mimic_offset.to(device).unsqueeze(0))
            model.mimic_k_res.data.copy_(mimic_k_res.to(device).unsqueeze(0))

    return init_joint_angles.to(device)


def compute_action_dim(tree_struct: str) -> tuple[int, int, int]:
    joint_list = np.array([int(x) for x in tree_struct.split("-")])
    total_joints = int(np.sum(joint_list))
    Jm = total_joints - 1
    design_dim = total_joints + total_joints * 6 + Jm + Jm + Jm  # link_lengths + joint_orient + mimic_offset + mimic_nonmajor_offset + mimic_k_res
    action_dim = design_dim + total_joints  # + init_joint_angles
    return total_joints, design_dim, action_dim

def _smooth_offset_1d(T: int, rng: np.random.RandomState, sigma: float, n_knots: int) -> np.ndarray:
    """Piecewise-linear smooth noise (low-frequency)."""
    if T <= 1 or sigma <= 0:
        return np.zeros((T,), dtype=np.float32)

    n_knots = max(2, min(int(n_knots), T))
    knot_t = np.linspace(0, T - 1, n_knots, dtype=np.float32)
    knot_v = (rng.randn(n_knots).astype(np.float32) * float(sigma))
    knot_v[0] = 0.0  # keep start fixed so augmentation is relative/smooth from t=0
    t = np.arange(T, dtype=np.float32)
    return np.interp(t, knot_t, knot_v).astype(np.float32)


def maybe_augment_contact_points(
    cp: np.ndarray,
    sigma: float = 0.0,       # meters (e.g., 0.001 = 1 mm)
    prob: float = 0.0,        # apply probability
    n_knots: int = 6,
    seed: int | None = None,
) -> np.ndarray:
    """
    cp: (T,2,3) float32
    Returns augmented cp with a smooth shared 3D offset trajectory.
    """
    if sigma <= 0 or prob <= 0:
        return cp

    rng = np.random.RandomState(int(seed) if seed is not None else None)
    if rng.rand() > float(prob):
        return cp

    T = int(cp.shape[0])
    off = np.stack([
        _smooth_offset_1d(T, rng, sigma=sigma, n_knots=n_knots),
        _smooth_offset_1d(T, rng, sigma=sigma, n_knots=n_knots),
        _smooth_offset_1d(T, rng, sigma=sigma, n_knots=n_knots),
    ], axis=-1)  # (T,3)

    cp_aug = cp.copy()
    cp_aug += off[:, None, :]   # same offset applied to both contact points
    return cp_aug.astype(np.float32, copy=False)

# -----------------------------
# Actor: conditional diagonal Gaussian
# -----------------------------

class CondFixedStdActor(nn.Module):
    def __init__(
        self,
        ctx_dim: int,
        action_dim: int,
        hidden: int = 256,
        layers: int = 3,
        fixed_std: float = 0.5,
    ):
        super().__init__()
        self.ctx_dim = int(ctx_dim)
        self.action_dim = int(action_dim)
        self.fixed_std = float(fixed_std)

        hs = [self.ctx_dim] + [int(hidden)] * int(layers) + [self.action_dim]
        net = []
        for i in range(len(hs) - 2):
            net += [nn.Linear(hs[i], hs[i+1]), nn.SiLU()]
        net += [nn.Linear(hs[-2], hs[-1])]
        self.net = nn.Sequential(*net)

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.5)
                nn.init.zeros_(m.bias)

    def forward(self, ctx_B_D: torch.Tensor) -> torch.Tensor:
        # deterministic anchor / mean only
        mu = self.net(ctx_B_D)
        return mu

    @torch.no_grad()
    def sample(self, ctx_1_D: torch.Tensor, K: int) -> torch.Tensor:
        mu = self.forward(ctx_1_D)  # (1,A)
        eps = torch.randn((int(K), self.action_dim), device=ctx_1_D.device, dtype=ctx_1_D.dtype)
        return mu + self.fixed_std * eps


# -----------------------------
# Parallel evaluator: each task is (action, path)
# -----------------------------

def eval_worker_loop(worker_rank: int, gpu_id: int, cfg: dict, task_q, result_q):
    torch.set_num_threads(1)
    np.random.seed(cfg["seed"] + 1000 * worker_rank)
    torch.manual_seed(cfg["seed"] + 1000 * worker_rank)

    device = f"cuda:{gpu_id}"
    torch.cuda.set_device(gpu_id)

    joint_list = np.array([int(x) for x in cfg["tree_struct"].split("-")])
    mimic_arr = np.array([int(x) for x in cfg["mimic_arr"].strip()], dtype=bool)
    if mimic_arr.sum() == 0:
        mimic_arr = None

    motor = get_motor(cfg.get("motor"))
    model = KinematicsTreeLearner(
        joint_list,
        device=device,
        freeze_design=False,
        is_mimic=True,
        mimic_arr=mimic_arr,
        motor=motor,
    ).to(device)

    finger_gen = FingerGen(verbose=False, motor=motor)

    cache_path = None
    cache_cp_t = None
    cache_aug_seed = None

    while True:
        item = task_q.get()
        if item is None:
            break

        task_id, a_np, path, aug_seed = item
        a = torch.from_numpy(a_np).to(device).unsqueeze(0)

        if (path != cache_path) or (aug_seed != cache_aug_seed):
            cp = load_traj_npz(path)  # (T,2,3)
            cp = maybe_augment_contact_points(
                cp,
                sigma=float(cfg.get("traj_aug_sigma", 0.0)),
                prob=float(cfg.get("traj_aug_prob", 0.0)),
                n_knots=int(cfg.get("traj_aug_knots", 6)),
                seed=int(aug_seed) if aug_seed is not None else None,
            )
            cache_cp_t = torch.from_numpy(cp).to(torch.float32).to(device)
            cache_path = path
            cache_aug_seed = aug_seed

        traj_indices = np.array([[0, int(cache_cp_t.shape[0])]], dtype=np.int64)
        init_angles_detached = decode_and_apply_action(model, a.detach())

        steps = cfg["inner_steps"]
        joint_angles, final_loss, num_converged = model.joint_opt(
            contact_points=cache_cp_t,
            traj_indices=traj_indices,
            init_joint_angles=init_angles_detached,
            freeze_design=False,
            steps=steps,
            lr=cfg["inner_lr"],
            design_lr=cfg["design_lr"],
            max_traj=-1,
            print_flag=False,
        )

        # Bennett collision penalty
        finger_gen.load_design_from_model(model, joint_angles)
        bennett_pen = 0.0
        angle_diff_pen = []
        # compute 0 and 2 other random frames
        random_frames = np.random.randint(0, joint_angles.shape[0], 2)
        random_frames = np.concatenate([[0], random_frames])
        for i in random_frames:
            finger_gen.generate_finger(0, add_end_bar=True, use_idx=str(int(i)), angle_diff=True)
            bennett_pen += finger_gen.get_total_collisions()
            angle_diff_pen.append(finger_gen.angle_diff_list)
            finger_gen.reset()
        angle_diff = np.vstack(angle_diff_pen)
        angle_diff_value = np.sum(np.abs(angle_diff[:-1, :] - angle_diff[1:, :]))

        b = torch.tensor(float(bennett_pen), dtype=torch.float32)
        a = torch.tensor(float(angle_diff_value * 1e2), dtype=torch.float32)
        l = torch.tensor(float(final_loss), dtype=torch.float32)

        s_bennett = torch.sigmoid((8.0 - b) / 2.0)
        s_angle = torch.sigmoid((0.1 - a) / 0.025)
        s_loss = torch.sigmoid((100.0 - l) / 25.0)

        reward = s_bennett * s_angle * s_loss

        result_q.put((
            task_id,
            reward,
            float(final_loss),
            float(bennett_pen),
            float(angle_diff_value),
            int(num_converged),
        ))


class MPEvaluator:
    def __init__(self, cfg: dict, gpu_ids: list[int], procs_per_gpu: int):
        self.cfg = dict(cfg)
        self.gpu_ids = list(gpu_ids)
        self.procs_per_gpu = int(procs_per_gpu)
        self.num_workers = len(self.gpu_ids) * self.procs_per_gpu

        ctx = mp.get_context("spawn")
        self.task_q = ctx.Queue(maxsize=2048)
        self.result_q = ctx.Queue(maxsize=2048)

        self.procs = []
        for w in range(self.num_workers):
            gpu_id = self.gpu_ids[w // self.procs_per_gpu]
            p = ctx.Process(
                target=eval_worker_loop,
                args=(w, gpu_id, self.cfg, self.task_q, self.result_q),
                daemon=True,
            )
            p.start()
            self.procs.append(p)

    def eval_actions(self, actions_np: np.ndarray, path: str, aug_seed: int | None = None) -> list[dict]:
        K = int(actions_np.shape[0])
        for i in range(K):
            self.task_q.put((i, actions_np[i], path, aug_seed))

        out = [None] * K
        for _ in range(K):
            task_id, reward, final_loss, bennett_pen, angle_diff_value, converged = self.result_q.get()
            out[task_id] = {
                "reward": reward,
                "final_loss": final_loss,
                "bennett_pen": bennett_pen,
                "angle_diff_value": angle_diff_value,
                "converged": converged,
            }
        return out

    def close(self):
        for _ in self.procs:
            self.task_q.put(None)
        for p in self.procs:
            p.join(timeout=5)


# -----------------------------
# Main training loop
# -----------------------------

def train(args):
    seed = int(args.seed)
    if seed == -1:
        seed = np.random.randint(0, 1_000_000)
    print(f"Using seed: {seed}")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Build file pool
    traj_dir = resolve_data_path(args.traj_dir)
    files = discover_npz_files(traj_dir, recursive=True)
    if len(files) == 0:
        raise FileNotFoundError(f"No .npz found under {traj_dir}")

    if args.max_files > 0 and len(files) > int(args.max_files):
        # pick a fixed subset once (so training is reproducible-ish)
        rng = np.random.RandomState(seed)
        idx = rng.choice(len(files), size=int(args.max_files), replace=False)
        files = [files[i] for i in idx]
        files.sort()

    print(f"[data] pool_size={len(files)} (traj_dir={traj_dir}, max_files={args.max_files})")

    # action dim
    total_joints, design_dim, action_dim = compute_action_dim(args.tree_struct)
    print(f"[action] total_joints={total_joints} design_dim={design_dim} action_dim={action_dim}")

    # encoder
    latent_encoder = None
    if args.latent_ckpt is not None and str(args.latent_ckpt).strip() != "":
        latent_encoder = ContactLatentEncoder(args.latent_ckpt, device=args.actor_device)
        ctx_dim = latent_encoder.cfg.z_dim + 1
        print(f"[encoder] loaded {latent_encoder.cfg.model} L={latent_encoder.cfg.L} z_dim={latent_encoder.cfg.z_dim} -> ctx_dim={ctx_dim}")
    else:
        ctx_dim = 18
        print("[encoder] no --latent_ckpt, using 18D simple stats")

    # actor
    device_actor = torch.device(args.actor_device)
    actor = CondFixedStdActor(
        ctx_dim=ctx_dim,
        action_dim=action_dim,
        hidden=args.actor_hidden,
        layers=args.actor_layers,
        fixed_std=args.fixed_std,
    ).to(device_actor)
    opt = torch.optim.Adam(actor.parameters(), lr=float(args.actor_lr))

    # evaluator
    mp_cfg = dict(
        seed=seed,
        motor=args.motor,
        tree_struct=args.tree_struct,
        mimic_arr=args.mimic_arr,
        inner_steps=args.inner_steps,
        inner_lr=args.inner_lr,
        design_lr=args.design_lr,
        traj_aug_prob=args.traj_aug_prob,
        traj_aug_sigma=args.traj_aug_sigma,
        traj_aug_knots=args.traj_aug_knots,
    )
    evaluator = MPEvaluator(mp_cfg, gpu_ids=args.gpu_ids, procs_per_gpu=args.procs_per_gpu)

    # logging + ckpt
    os.makedirs(args.save_dir, exist_ok=True)
    run_name = f"cond_best_actor_{args.tree_struct}_{args.mimic_arr}_dir_k{args.k_samples}_instep{args.inner_steps}_{time.strftime('%Y-%m-%d_%H-%M-%S')}_seed{seed}_std{args.fixed_std}"
    writer = SummaryWriter(log_dir=os.path.join("runs", run_name))

    def save_ckpt(ep: int, best_overall: dict, final: bool = False):
        tag = "final" if final else f"ep{ep:06d}"
        path = os.path.join(args.save_dir, f"{run_name}_{tag}.pt")
        torch.save({
            "ep": ep,
            "run_name": run_name,
            "cfg": vars(args),
            "actor": actor.state_dict(),
            "opt": opt.state_dict(),
            "best_overall": best_overall,
        }, path)
        print(f"[save] {path}")

    best_overall = {"reward": -1e18, "path": None, "final_loss": None, "bennett_pen": None, "angle_diff_value": None, "action": None}

    K = int(args.k_samples)

    for ep in range(int(args.episodes)):
        path = random.choice(files)
        cp = load_traj_npz(path)  # (T,2,3)
        aug_seed = np.random.randint(0, 1000000)
        cp = maybe_augment_contact_points(
            cp,
            sigma=float(args.traj_aug_sigma),
            prob=float(args.traj_aug_prob),
            n_knots=int(args.traj_aug_knots),
            seed=int(aug_seed),
        )

        # ctx
        if latent_encoder is not None:
            ctx = latent_encoder.encode(cp).to(device_actor)
        else:
            ctx = extract_obs_simple(torch.from_numpy(cp)).to(torch.float32).to(device_actor)
        ctx_1 = ctx.view(1, -1)

        # sample actions
        with torch.no_grad():
            actions = actor.sample(ctx_1, K=K)
        actions_np = actions.detach().cpu().numpy().astype(np.float32)

        # evaluate
        results = evaluator.eval_actions(actions_np, path=path, aug_seed=aug_seed)
        rewards = np.array([r["reward"] for r in results], dtype=np.float32)
        losses  = np.array([r["final_loss"] for r in results], dtype=np.float32)
        pens    = np.array([r["bennett_pen"] for r in results], dtype=np.float32)
        angle_diff_values = np.array([r["angle_diff_value"] for r in results], dtype=np.float32)


        # supervise only the single best sampled action (highest reward)
        best_idx = int(np.argmax(rewards))
        target_best_action = actions[best_idx].detach()   # (A,)
        mu = actor(ctx_1).squeeze(0)                      # (A,)
        loss_actor = ((mu - target_best_action) ** 2).mean()
        loss = loss_actor

        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(actor.parameters(), max_norm=float(args.grad_clip))
        opt.step()

        # best
        b = best_idx
        if float(rewards[b]) > float(best_overall["reward"]):
            best_overall = {
                "reward": float(rewards[b]),
                "path": path,
                "final_loss": float(losses[b]),
                "bennett_pen": float(pens[b]),
                "angle_diff_value": float(angle_diff_values[b]),
                "action": actions_np[b].copy(),
            }

        # logs
        writer.add_scalar("train/reward_best_batch", float(rewards.max()), ep)
        writer.add_scalar("train/reward_mean_batch", float(rewards.mean()), ep)
        writer.add_scalar("train/final_loss_best_batch", float(losses.min()), ep)
        writer.add_scalar("train/bennett_pen_best_batch", float(pens.min()), ep)
        writer.add_scalar("train/angle_diff_value_best_batch", float(angle_diff_values.min()), ep)
        writer.add_scalar("train/loss_actor", float(loss_actor.item()), ep)
        writer.add_scalar("train/best_overall_reward", float(best_overall["reward"]), ep)
        writer.add_scalar("train/ctx_norm", float(ctx.norm().item()), ep)

        if ep % int(args.print_every) == 0:
            print(
                f"[ep {ep:06d}] "
                f"best_batch={rewards.max():.3f} mean_batch={rewards.mean():.3f} "
                f"loss_actor={loss_actor.item():.6f} "
                f"best_overall={best_overall['reward']:.3f}"
            )
            writer.flush()

        if (ep + 1) % int(args.save_every) == 0:
            save_ckpt(ep, best_overall, final=False)

    writer.close()
    evaluator.close()
    save_ckpt(int(args.episodes) - 1, best_overall, final=True)
    print("[done] best_overall:", best_overall)


def build_argparser():
    p = argparse.ArgumentParser()

    # data
    p.add_argument("--traj_dir", type=str, default="oakink_contact_tip",
                   help="Contact-trajectory directory: bare name under data/, or a path.")
    p.add_argument("--max_files", type=int, default=-1, help="Max number of files to sample from (<=0 => all).")

    # hardware/design
    p.add_argument("--gpu_ids", metavar="GPU_ID", type=int, nargs="+", required=True)
    p.add_argument("--procs_per_gpu", type=int, default=2)
    p.add_argument("--tree_struct", type=str, default="1-2-2")
    p.add_argument("--mimic_arr", type=str, default="0101")
    add_motor_arg(p)

    # evaluation inner opt
    p.add_argument("--inner_steps", type=int, default=500)
    p.add_argument("--inner_lr", type=float, default=5e-3)
    p.add_argument("--design_lr", type=float, default=5e-3)

    # encoder
    p.add_argument("--latent_ckpt", type=str, default=None, help="AE ckpt from train_latent.py (optional).")
    p.add_argument("--actor_device", type=str, default="cpu", help="cpu is fine; eval dominates.")

    # actor training
    p.add_argument("--actor_lr", type=float, default=2e-4)
    p.add_argument("--actor_hidden", type=int, default=256)
    p.add_argument("--actor_layers", type=int, default=3)
    p.add_argument("--fixed_std", type=float, default=1.0,
                   help="Fixed sampling std used by actor.sample(); actor only learns the mean/anchor.")

    p.add_argument("--episodes", type=int, default=5000)
    p.add_argument("--k_samples", type=int, default=8)
    p.add_argument("--grad_clip", type=float, default=5.0)

    # augmenting inputs
    p.add_argument("--traj_aug_prob", type=float, default=0.7,
               help="Probability to apply smooth trajectory offset augmentation.")
    p.add_argument("--traj_aug_sigma", type=float, default=0.0015,
                help="Std (meters) for smooth offset knots. 0.0015 = 1.5 mm.")
    p.add_argument("--traj_aug_knots", type=int, default=6,
                help="Number of knots for piecewise-linear smooth offset.")

    # misc
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--print_every", type=int, default=50)
    p.add_argument("--save_dir", type=str, default="runs_ckpt_cond_actor_dir")
    p.add_argument("--save_every", type=int, default=200)
    p.add_argument("--log_prefix", type=str, default="")

    return p


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    args = build_argparser().parse_args()
    print(f"tree_struct: {args.tree_struct}, mimic_arr: {args.mimic_arr}, latent_ckpt: {args.latent_ckpt}, episodes: {args.episodes}, k_samples: {args.k_samples}, fixed_std: {args.fixed_std}, print_every: {args.print_every}, save_every: {args.save_every}")
    train(args)
