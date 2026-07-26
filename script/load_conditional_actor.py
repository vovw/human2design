#!/usr/bin/env python3
"""
Generate a low-DoF hand design for a single trajectory using a trained
conditional actor (from conditional_best_actor.py) as the warm-start of a
CEM search, followed by a final long gradient-descent refinement.

Example
-------
python load_conditional_actor.py \
  --actor_ckpt runs_ckpt_cond_actor_dir/cond_best_actor_1-2-2_0101_dir_k8_instep500_2026-02-24_19-22-13_seed42_std1.0_final.pt \
  --latent_ckpt contact_ae_model/ae_best_mlp_L512_z128_mix.pt \
  --seq_name some_seq \
  --gpu_ids 0 1 2 3 \
  --episodes 1000 --k_samples 8
"""

import os
import time
import argparse
import numpy as np
import torch
import torch.multiprocessing as mp

from ktree_rotbnt_offsetfix import (
    KinematicsTreeLearner,
    MIN_JOINT_ANGLE,
    MIN_LINK_LENGTH,
    MAX_LINK_LENGTH,
)
from script.script_utils import load_contact_data
from design_gen.finger_gen_offset import FingerGen

import conditional_best_actor as cond


# ---------------------------------------------------------------------------
# Action decoding — matches conditional_actor.py (includes mimic_nonmajor_offset)
# ---------------------------------------------------------------------------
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

    link_lengths = MIN_LINK_LENGTH + (MAX_LINK_LENGTH - MIN_LINK_LENGTH) * torch.sigmoid(raw_ll)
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


def eval_worker_loop(worker_rank, gpu_id, cfg, task_q, result_q):
    torch.set_num_threads(1)
    np.random.seed(cfg["seed"] + 1000 * worker_rank)
    torch.manual_seed(cfg["seed"] + 1000 * worker_rank)

    device = f"cuda:{gpu_id}"
    torch.cuda.set_device(gpu_id)

    joint_list = np.array([int(x) for x in cfg["tree_struct"].split("-")])
    mimic_arr = np.array([int(x) for x in cfg["mimic_arr"].strip()], dtype=bool)
    if mimic_arr.sum() == 0:
        mimic_arr = None

    model = KinematicsTreeLearner(
        joint_list, device=device, freeze_design=False,
        is_mimic=True, mimic_arr=mimic_arr,
    ).to(device)

    finger_gen = FingerGen(verbose=False)

    contact_points_np, traj_indices, file_names = load_contact_data(
        cfg["seq_name"], start_frame=0, end_frame=-1, max_traj=-1,
        side="rh", frame_skip=-1, random_traj=False,
        contact_file_path=cfg.get("contact_file_path"),
        want_orient=False, data_dir=cfg.get("data_dir", "oakink_contact_tip"),
    )
    contact_points = torch.from_numpy(contact_points_np).float().to(device)

    while True:
        item = task_q.get()
        if item is None:
            break

        task_id, a_np = item
        a = torch.from_numpy(a_np).to(device).unsqueeze(0)
        init_angles = decode_and_apply_action(model, a.detach())

        steps = cfg["inner_steps"]
        t0_opt = time.perf_counter()
        joint_angles, final_loss, num_converged = model.joint_opt(
            contact_points=contact_points,
            traj_indices=traj_indices,
            init_joint_angles=init_angles,
            freeze_design=False,
            steps=steps,
            lr=cfg["inner_lr"],
            design_lr=cfg["design_lr"],
            max_traj=-1,
            print_flag=False,
        )
        t_opt = time.perf_counter() - t0_opt

        t0_col = time.perf_counter()
        finger_gen.load_design_from_model(model, joint_angles)
        bennett_pen = 0.0
        angle_diff_pen = []
        random_frames = np.random.randint(0, joint_angles.shape[0], 2)
        random_frames = np.concatenate([[0], random_frames])
        for i in random_frames:
            finger_gen.generate_finger(0, add_end_bar=True, use_idx=str(int(i)), angle_diff=True)
            bennett_pen += finger_gen.get_total_collisions()
            angle_diff_pen.append(finger_gen.angle_diff_list)
            finger_gen.reset()
        angle_diff = np.vstack(angle_diff_pen)
        angle_diff_value = np.sum(np.abs(angle_diff[:-1, :] - angle_diff[1:, :]))
        t_col = time.perf_counter() - t0_col

        # Reward — matches parallel_cem_norm.py exactly
        b = torch.tensor(float(bennett_pen), dtype=torch.float32)
        ad = torch.tensor(float(angle_diff_value * 1e2), dtype=torch.float32)
        l = torch.tensor(float(final_loss), dtype=torch.float32)

        s_bennett = torch.sigmoid((8.0 - b) / 2.0)
        s_angle = torch.sigmoid((0.1 - ad) / 0.025)
        s_loss = torch.sigmoid((100.0 - l) / 25.0)

        reward = s_bennett * s_angle * s_loss

        result_q.put((
            task_id, reward, float(final_loss),
            float(bennett_pen), float(angle_diff_value),
            int(num_converged), float(t_opt), float(t_col),
        ))


class MPEvaluator:
    def __init__(self, cfg, gpu_ids, procs_per_gpu):
        self.cfg = dict(cfg)
        self.gpu_ids = list(gpu_ids)
        self.procs_per_gpu = int(procs_per_gpu)
        self.num_workers = len(self.gpu_ids) * self.procs_per_gpu

        ctx = mp.get_context("spawn")
        self.task_q = ctx.Queue(maxsize=1024)
        self.result_q = ctx.Queue(maxsize=1024)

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

    def eval_actions(self, actions_np):
        K = actions_np.shape[0]
        for i in range(K):
            self.task_q.put((i, actions_np[i]))
        out = [None] * K
        for _ in range(K):
            task_id, reward, final_loss, bennett_pen, angle_diff_value, converged, t_opt, t_col = self.result_q.get()
            out[task_id] = {
                "reward": reward,
                "final_loss": final_loss,
                "bennett_pen": bennett_pen,
                "angle_diff_value": angle_diff_value,
                "converged": converged,
                "t_opt": t_opt,
                "t_col": t_col,
            }
        return out

    def close(self):
        for _ in self.procs:
            self.task_q.put(None)
        for p in self.procs:
            p.join(timeout=5)


# ---------------------------------------------------------------------------
# Actor loading
# ---------------------------------------------------------------------------

def load_actor(actor_ckpt, actor_device, tree_struct, mimic_arr, latent_ckpt_override=None, device="cpu"):
    ckpt = torch.load(actor_ckpt, map_location=device, weights_only=False)
    cfg = ckpt.get("cfg", {})

    tree_struct = tree_struct or cfg.get("tree_struct", "1-2-2")
    mimic_arr = mimic_arr or cfg.get("mimic_arr", "0101")
    total_joints, _design_dim, action_dim = cond.compute_action_dim(tree_struct)

    encoder = None
    ctx_dim = 18
    latent_ckpt = latent_ckpt_override or cfg.get("latent_ckpt", None)
    if latent_ckpt is not None and str(latent_ckpt).strip():
        print(f"[encoder] loading latent encoder from: {latent_ckpt}")
        encoder = cond.ContactLatentEncoder(str(latent_ckpt), device=actor_device)
        ctx_dim = int(encoder.cfg.z_dim) + 1
        print(f"[encoder] model={encoder.cfg.model} z_dim={encoder.cfg.z_dim} -> ctx_dim={ctx_dim}")
    else:
        print("[encoder] no latent_ckpt, using 18D simple stats")

    actor = cond.CondFixedStdActor(
        ctx_dim=ctx_dim,
        action_dim=action_dim,
        hidden=int(cfg.get("actor_hidden", 256)),
        layers=int(cfg.get("actor_layers", 3)),
    ).to(torch.device(actor_device))
    actor.load_state_dict(ckpt["actor"], strict=True)
    actor.eval()

    return actor, encoder, {
        "tree_struct": tree_struct,
        "mimic_arr": mimic_arr,
        "total_joints": total_joints,
        "action_dim": action_dim,
        "ctx_dim": ctx_dim,
    }


def build_ctx(contact_points_np, encoder, actor_device):
    """Build the observation/context vector for the actor, same as training."""
    if encoder is not None:
        ctx = encoder.encode(contact_points_np).to(torch.device(actor_device))
    else:
        cp_t = torch.from_numpy(contact_points_np).to(torch.float32)
        ctx = cond.extract_obs_simple(cp_t).to(torch.device(actor_device))
    return ctx.view(1, -1)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--actor_ckpt", type=str, required=True)
    p.add_argument("--latent_ckpt", type=str, required=True, help="Override latent encoder path (otherwise read from actor ckpt)")
    # same args as parallel_cem_norm
    p.add_argument("--seq_name", type=str, default="scene_01__A008++seq__6803df6444210e558b06__2023-04-23-11-33-27_rh_contact")
    p.add_argument("--gpu_ids", metavar="GPU_ID", type=int, nargs="+", required=True)
    p.add_argument("--procs_per_gpu", type=int, default=2)
    p.add_argument("--tree_struct", type=str, default="1-2-2")
    p.add_argument("--mimic_arr", type=str, default="0101")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--inner_steps", type=int, default=500)
    p.add_argument("--episodes", type=int, default=500)
    p.add_argument("--final_steps", type=int, default=10000)
    p.add_argument("--k_samples", type=int, default=16)
    p.add_argument("--inner_lr", type=float, default=5e-3)
    p.add_argument("--design_lr", type=float, default=5e-3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log_prefix", type=str, default="")
    p.add_argument("--save_dir", type=str, default="runs_ckpt_actor_eval")
    p.add_argument("--contact_file_path", type=str, default=None)
    p.add_argument("--data_dir", type=str, default="oakink_contact_tip",
                   help="Contact-trajectory directory: bare name under data/, or a path")
    p.add_argument("--out_dir", type=str, default="ktree_rotbnt",
                   help="Output subdirectory under data/ (or a path)")
    p.add_argument("--actor_device", type=str, default="cpu")
    p.add_argument("--resume", type=str, default=None)
    # CEM hyper-params (applied on top of actor warm-start)
    p.add_argument("--cem_elite_frac", type=float, default=0.3)
    p.add_argument("--cem_alpha", type=float, default=0.1)
    p.add_argument("--cem_std_min", type=float, default=0.4)
    p.add_argument("--cem_std_max", type=float, default=2.0)
    p.add_argument("--print_final", action="store_true")
    p.add_argument("--reduction_final", type=str, default="mean")
    args = p.parse_args()

    seed = int(args.seed)
    if seed == -1:
        seed = np.random.randint(0, 1000000)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
    print(f"Using seed: {seed}")
    print(f"Using GPU IDs: {args.gpu_ids}")

    # Load actor
    actor, encoder, meta = load_actor(
        args.actor_ckpt, args.actor_device,
        tree_struct=args.tree_struct, mimic_arr=args.mimic_arr,
        latent_ckpt_override=args.latent_ckpt,
        device=f"cuda:{args.gpu_ids[0]}"
    )
    print(f"[actor] loaded from {args.actor_ckpt}")
    print(f"[actor] action_dim={meta['action_dim']} ctx_dim={meta['ctx_dim']} "
          f"tree_struct={meta['tree_struct']} mimic_arr={meta['mimic_arr']}")
    action_dim = meta['action_dim']

    # Load contact data (same as parallel_cem_norm)
    contact_points_np, traj_indices, file_names = load_contact_data(
        args.seq_name, start_frame=0, end_frame=-1, max_traj=-1,
        side="rh", frame_skip=-1, random_traj=False,
        contact_file_path=args.contact_file_path,
        want_orient=False, data_dir=args.data_dir,
    )
    print(f"[data] contact_points shape: {contact_points_np.shape}")

    # Build context for actor
    ctx_1 = build_ctx(contact_points_np, encoder, args.actor_device)

    # Evaluator (uses same reward as parallel_cem_norm)
    mp_cfg = dict(
        seq_name=args.seq_name,
        tree_struct=meta["tree_struct"],
        mimic_arr=meta["mimic_arr"],
        seed=seed,
        inner_steps=args.inner_steps,
        inner_lr=args.inner_lr,
        design_lr=args.design_lr,
        contact_file_path=args.contact_file_path,
        data_dir=args.data_dir,
    )
    evaluator = MPEvaluator(mp_cfg, gpu_ids=args.gpu_ids, procs_per_gpu=args.procs_per_gpu)

    episodes = args.episodes
    K = args.k_samples
    cem_elite_frac = args.cem_elite_frac
    cem_alpha = args.cem_alpha
    cem_std_min = args.cem_std_min
    cem_std_max = args.cem_std_max
    std_init = 1.0

    # Extract actor's (mu, std) for this trajectory as CEM warm-start
    with torch.no_grad():
        actor_mu = actor(ctx_1)  # (1, action_dim)
        mu = actor_mu.squeeze(0).cpu()
        std = torch.full((action_dim,), float(std_init), dtype=torch.float32)
    print(f"[actor init] mu norm={mu.norm():.4f}  std mean={std.mean():.4f} "
          f"min={std.min():.4f} max={std.max():.4f}")

    best_overall = {
        "reward": -1e18, "final_loss": None, "bennett_pen": None,
        "angle_diff_value": None, "converged": 0, "sample_a": None,
    }

    archive_keep_k = 100
    archive_actions = []
    archive_rewards = []

    # get the file name of contact file path
    if args.contact_file_path is not None:
        file_name = os.path.basename(args.contact_file_path).split(".")[0]
    else:
        file_name = args.seq_name
    actor_checkpoint_name = os.path.basename(args.actor_ckpt)
    os.makedirs(args.save_dir, exist_ok=True)
    run_name = (f"actor_cem{args.log_prefix}_{file_name}_sd{seed}"
                f"_s{args.inner_steps}_k{K}_dl{args.design_lr}"
                f"_{time.strftime('%Y-%m-%d_%H-%M-%S')}"
                f"_{actor_checkpoint_name}")

    # Resume logic (similar to parallel_cem_norm)
    ep_start = 0
    if args.resume is not None and os.path.isfile(args.resume):
        ckpt = torch.load(args.resume, map_location="cpu")
        if "mu" in ckpt and "std" in ckpt:
            with torch.no_grad():
                mu.copy_(ckpt["mu"])
                std.copy_(ckpt["std"])
        if "archive_actions" in ckpt and "archive_rewards" in ckpt:
            # Stored as CPU tensors; keep lists for consistency
            archive_actions = [ckpt["archive_actions"]]
            archive_rewards = [ckpt["archive_rewards"]]
        if "best_overall" in ckpt:
            best_overall = ckpt["best_overall"]
        if "ep" in ckpt:
            ep_start = int(ckpt["ep"]) + 1
        if "run_name" in ckpt:
            run_name = ckpt["run_name"]
        print(f"[resume] Loaded CEM checkpoint from {args.resume} (resume at ep={ep_start})")

    from torch.utils.tensorboard import SummaryWriter
    writer = SummaryWriter(
        log_dir=f"runs/{run_name}"
    )

    def save_checkpoint(ep_idx, final=False):
        tag = "final" if final else f"ep{ep_idx:04d}"
        path = os.path.join(args.save_dir, f"{run_name}_{tag}.pt")
        ckpt = {
            "cfg": {
                "seq_name": args.seq_name,
                "tree_struct": meta["tree_struct"],
                "mimic_arr_str": meta["mimic_arr"],
                "device": args.device,
                "seed": seed,
                "episodes": episodes,
                "inner_steps": args.inner_steps,
                "inner_lr": args.inner_lr,
                "design_lr": args.design_lr,
                "k_samples": K,
                "log_prefix": args.log_prefix,
                "archive_keep_k": archive_keep_k,
            },
            "run_name": run_name,
            "ep": ep_idx,
            "timestamp": time.strftime("%Y-%m-%d_%H-%M-%S"),
            "mu": mu.detach().cpu(),
            "std": std.detach().cpu(),
            "archive_actions": (torch.cat(archive_actions, dim=0).detach().cpu() if len(archive_actions) > 0 else torch.empty((0, action_dim))),
            "archive_rewards": (torch.cat(archive_rewards, dim=0).detach().cpu() if len(archive_rewards) > 0 else torch.empty((0,))),
            "best_overall": best_overall,
        }
        torch.save(ckpt, path)
        print(f"[save] {path}")

    t_start = time.time()
    for ep in range(ep_start, episodes):
        # Sample from CEM distribution (seeded from actor)
        dist = torch.distributions.Normal(mu, std)
        actions_t = dist.sample((K,))
        actions_np = actions_t.numpy().astype(np.float32)

        results = evaluator.eval_actions(actions_np)

        rewards = []
        t_opts, t_cols = [], []
        best_ep = {"reward": -1e18}
        for i, r in enumerate(results):
            rew = float(r["reward"])
            rewards.append(rew)
            t_opts.append(r["t_opt"])
            t_cols.append(r["t_col"])
            if rew > best_ep["reward"]:
                best_ep = {
                    "reward": rew,
                    "final_loss": r["final_loss"],
                    "bennett_pen": r["bennett_pen"],
                    "angle_diff_value": r["angle_diff_value"],
                    "converged": r["converged"],
                    "sample_a": torch.from_numpy(actions_np[i]).unsqueeze(0),
                }

        if best_ep["reward"] > best_overall["reward"]:
            best_overall = dict(best_ep)

        # CEM update (archive + elite fit + EMA)
        rewards_t = torch.tensor(rewards, dtype=torch.float32)
        archive_actions.append(actions_t.detach())
        archive_rewards.append(rewards_t.detach())

        all_a = torch.cat(archive_actions, dim=0)
        all_r = torch.cat(archive_rewards, dim=0)

        n_elite = max(1, int(all_a.shape[0] * cem_elite_frac))
        elite_idx = torch.topk(all_r, k=n_elite, largest=True).indices
        elite_a = all_a[elite_idx]
        elite_r_mean = all_r[elite_idx].mean().item()

        mu_elite = elite_a.mean(dim=0)
        std_elite = elite_a.std(dim=0, unbiased=False).clamp_min(cem_std_min)

        # keep the top k actions and rewards
        if all_a.shape[0] > archive_keep_k:
            keep_idx = torch.topk(all_r, k=archive_keep_k, largest=True).indices
            all_a = all_a[keep_idx]
            all_r = all_r[keep_idx]

            archive_actions = [all_a]
            archive_rewards = [all_r]

        with torch.no_grad():
            mu.mul_(1.0 - cem_alpha).add_(cem_alpha * mu_elite)
            std.mul_(1.0 - cem_alpha).add_(cem_alpha * std_elite)

        mean_t_opt = np.mean(t_opts)
        mean_t_col = np.mean(t_cols)
        mean_reward = rewards_t.mean().item()

        writer.add_scalar("train/best_loss", best_overall["final_loss"], ep)
        writer.add_scalar("train/best_reward", best_overall["reward"], ep)
        writer.add_scalar("train/bennett_pen", best_overall["bennett_pen"], ep)
        writer.add_scalar("train/angle_diff_value", best_overall["angle_diff_value"], ep)
        writer.add_scalar("train/mean_reward", mean_reward, ep)
        writer.add_scalar("train/elite_reward_mean", elite_r_mean, ep)
        writer.add_scalar("train/converged", best_overall["converged"], ep)
        writer.add_scalar("train/std_mean", std.mean().item(), ep)

        if ep % 50 == 0:
            print(
                f"[ep {ep:04d}] "
                f"best_loss={best_overall['final_loss']:.4f} "
                f"bennett_pen={best_overall['bennett_pen']:.4f} "
                f"angle_diff_value={best_overall['angle_diff_value']:.4f} "
                f"best_reward={best_overall['reward']:.4f} "
                f"mean_reward={mean_reward:.4f} "
                f"converged={best_overall['converged']} "
                f"std_mean={std.mean():.4f} "
                f"t_opt={mean_t_opt:.3f}s t_col={mean_t_col:.3f}s"
            )
            writer.flush()

        if (ep + 1) % 50 == 0:
            save_checkpoint(ep, final=False)

    writer.close()
    evaluator.close()

    elapsed = time.time() - t_start
    print(f"\n[done] {episodes} episodes, {K} samples/ep, wall time: {elapsed:.1f}s")
    print(f"[best] reward={best_overall['reward']:.4f} "
          f"loss={best_overall['final_loss']:.4f} "
          f"bennett={best_overall['bennett_pen']:.4f} "
          f"angle_diff={best_overall['angle_diff_value']:.4f} "
          f"converged={best_overall['converged']}")

    # Run final long optimization on best action (same as parallel_cem_norm)
    device = f"cuda:{args.gpu_ids[0]}"
    joint_list = np.array([int(x) for x in meta["tree_struct"].split("-")])
    mimic_arr = np.array([int(x) for x in meta["mimic_arr"].strip()], dtype=bool)
    if mimic_arr.sum() == 0:
        mimic_arr = None

    contact_points = torch.from_numpy(contact_points_np).float().to(device)
    model = KinematicsTreeLearner(
        joint_list, device=device, freeze_design=False,
        is_mimic=True, mimic_arr=mimic_arr,
    ).to(device)

    best_sample_a = best_overall["sample_a"].to(device)
    init_angles = decode_and_apply_action(model, best_sample_a.detach())
    joint_angles, final_loss, num_converged = model.joint_opt(
        contact_points=contact_points,
        traj_indices=traj_indices,
        init_joint_angles=init_angles,
        freeze_design=False,
        steps=args.final_steps,
        lr=args.inner_lr,
        design_lr=args.design_lr,
        max_traj=-1,
        reduction=args.reduction_final,
        print_flag=args.print_final,
        print_every=10000,
    )
    print(f"\n[final opt] loss={final_loss:.4f} converged={num_converged} (steps={args.final_steps})")
    print(f"Link lengths: {np.array2string(model.link_lengths.detach().cpu().numpy(), formatter={'float_kind':lambda x: '%.3f' % x})}")
    print(f"Pre-link lengths: {np.array2string(model.pre_link_lengths.detach().cpu().numpy(), formatter={'float_kind':lambda x: '%.3f' % x})}")
    print(f"Mimic multiplier: {np.array2string(model.mimic_k_res.detach().cpu().numpy(), formatter={'float_kind':lambda x: '%.3f' % x})}")
    print(f"Mimic offset: {np.array2string(model.mimic_offset.detach().cpu().numpy(), formatter={'float_kind':lambda x: '%.3f' % x})}")

    pred, eff_angles, seg_ends, ranges, axes_list = model.forward_mimic_with_segments(torch.tensor(joint_angles, device=device))
    mimic_arr_str = meta["mimic_arr"]
    model.save_joint_angles(
        args.seq_name, args.out_dir, eff_angles, axes_list, seed,
        meta["tree_struct"], mimic_arr_str, final_loss, num_converged,
        traj_indices, file_names, False,
        suffix=file_name+"_actor",
    )

    save_checkpoint(episodes - 1, final=True)
    print(f"[save] {args.save_dir}/{run_name}_final.pt")


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
