import os
import argparse
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset, ConcatDataset


# -------------------------
# Utils
# -------------------------

def seed_all(seed: int):
    seed = int(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def discover_npz_files(root: str, recursive: bool) -> list[str]:
    root = os.path.expanduser(root)
    if not os.path.exists(root):
        raise FileNotFoundError(root)

    if os.path.isfile(root):
        if not root.endswith(".npz"):
            raise ValueError(f"Expected .npz file, got: {root}")
        return [root]

    if not os.path.isdir(root):
        raise NotADirectoryError(root)

    out = []
    if recursive:
        for dirpath, _, filenames in os.walk(root):
            for fn in filenames:
                if fn.endswith(".npz"):
                    out.append(os.path.join(dirpath, fn))
    else:
        out = [os.path.join(root, fn) for fn in os.listdir(root) if fn.endswith(".npz")]

    return sorted(out)

def resample_traj(x_T_2_3: torch.Tensor, L: int) -> torch.Tensor:
    """Linear-resample a trajectory to fixed length L.

    x_T_2_3: (T,2,3)
    returns: (L,2,3)
    """
    T = int(x_T_2_3.shape[0])
    if T == L:
        return x_T_2_3

    # reshape to (1, C, T) for interpolate; C=6
    x = x_T_2_3.reshape(T, 6).T.unsqueeze(0)  # (1,6,T)
    xL = F.interpolate(x, size=L, mode="linear", align_corners=False)  # (1,6,L)
    xL = xL.squeeze(0).T.reshape(L, 2, 3)  # (L,2,3)
    return xL

def traj_scale(x_L_2_3: torch.Tensor) -> torch.Tensor:
    """
    Scalar per-trajectory scale.
    x_L_2_3 should already be relative (origin-shifted).
    """
    L = int(x_L_2_3.shape[0])
    return x_L_2_3.reshape(L, -1).std(dim=0).mean().clamp_min(1e-6)


def load_dataset_from_dir(path: str, L: int, recursive: bool, max_files: int = -1) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Loads *.npz containing 'contact_points' (N,2,3).
    Returns:
      X: (M,L,6) normalized
      S: (M,)    per-traj scale to undo normalization
    """
    files = discover_npz_files(path, recursive=recursive)
    if max_files > 0:
        files = files[:max_files]
    if len(files) == 0:
        raise FileNotFoundError(f"No .npz files found under: {path}")

    X_list = []
    S_list = []
    skipped = 0

    for fp in files:
        try:
            d = np.load(fp, allow_pickle=True)
            if "contact_points" not in d:
                print(f"Skipping {fp} because it does not contain contact_points")
                skipped += 1
                continue
            cp = d["contact_points"]  # (N,2,3)
            if cp is None:
                print(f"Skipping {fp} because contact_points is None")
                skipped += 1
                continue
            cp = torch.from_numpy(cp).to(torch.float32)
            if cp.shape[1] < 2 or cp.shape[2] != 3:
                print(f"Skipping {fp} because contact_points has invalid shape {cp.shape}")
                skipped += 1
                continue

            # origin shift
            cp = cp - cp[:1]

            # resample
            x = resample_traj(cp[:, :2, :], L=L)  # (L,2,3)
            # scale normalize
            s = traj_scale(x)  # scalar
            x = (x / s).reshape(L, 6).contiguous()


            X_list.append(x)
            S_list.append(s)
        except Exception as e:
            print(f"Error loading {fp}: {e}")
            skipped += 1
            continue

    if len(X_list) == 0:
        raise RuntimeError(f"Loaded 0 valid sequences from: {path} (skipped={skipped})")

    X = torch.stack(X_list, dim=0).contiguous()  # (M,L,6)
    S = torch.stack(S_list, dim=0).to(torch.float32).contiguous()  # (M,)
    return X, S


def split_train_val(M: int, val_frac: float, seed: int) -> tuple[list[int], list[int]]:
    if M <= 1:
        return [0], []
    n_val = max(1, int(round(M * float(val_frac))))
    g = torch.Generator(device="cpu")
    g.manual_seed(int(seed))
    perm = torch.randperm(M, generator=g)
    val_idx = perm[:n_val].tolist()
    train_idx = perm[n_val:].tolist()
    return train_idx, val_idx


# -------------------------
# Models (MLP + Transformer)
# -------------------------

class MLPContactAE(nn.Module):
    def __init__(self, L: int, z_dim: int = 64, hidden: int = 512, dropout: float = 0.1):
        super().__init__()
        self.L = int(L)
        self.z_dim = int(z_dim)
        in_dim = self.L * 6

        self.enc = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, hidden // 4),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 4, self.z_dim),
        )
        self.dec = nn.Sequential(
            nn.Linear(self.z_dim, hidden // 4),
            nn.SiLU(),
            nn.Linear(hidden // 4, hidden // 2),
            nn.SiLU(),
            nn.Linear(hidden // 2, hidden),
            nn.SiLU(),
            nn.Linear(hidden, in_dim),
        )

    def forward(self, x_seq: torch.Tensor):
        # x_seq: (B,L,6)
        x = x_seq.reshape(x_seq.shape[0], -1)
        z = self.enc(x)
        x_hat = self.dec(z).reshape(x_seq.shape[0], self.L, 6)
        return x_hat, z


class SinusoidalPosEnc(nn.Module):
    def __init__(self, d_model: int, max_len: int = 4096):
        super().__init__()
        pe = torch.zeros(max_len, d_model, dtype=torch.float32)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, L: int, device: torch.device, dtype: torch.dtype):
        return self.pe[:L].to(device=device, dtype=dtype)


class TransformerContactAE(nn.Module):
    """
    Lightweight Transformer AE with a global bottleneck z.
    For long L, set --tfm_stride > 1 to reduce attention cost.
    """
    def __init__(
        self,
        L: int,
        z_dim: int = 64,
        d_model: int = 256,
        nhead: int = 8,
        layers: int = 4,
        ffn: int = 1024,
        dropout: float = 0.1,
        tfm_stride: int = 1,
    ):
        super().__init__()
        self.L = int(L)
        self.z_dim = int(z_dim)
        self.d_model = int(d_model)
        self.stride = int(max(1, tfm_stride))

        self.in_proj = nn.Linear(6, self.d_model)
        self.pos = SinusoidalPosEnc(self.d_model, max_len=max(4096, self.L))

        enc_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=int(nhead),
            dim_feedforward=int(ffn),
            dropout=float(dropout),
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=int(layers))

        dec_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=int(nhead),
            dim_feedforward=int(ffn),
            dropout=float(dropout),
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerEncoder(dec_layer, num_layers=int(layers))

        self.to_z = nn.Sequential(nn.LayerNorm(self.d_model), nn.Linear(self.d_model, self.z_dim))
        self.from_z = nn.Linear(self.z_dim, self.d_model)
        self.out_proj = nn.Linear(self.d_model, 6)

    def _down(self, x: torch.Tensor) -> torch.Tensor:
        if self.stride == 1:
            return x
        return x[:, :: self.stride, :]

    def _up(self, y: torch.Tensor) -> torch.Tensor:
        if y.shape[1] == self.L:
            return y
        y = y.transpose(1, 2)  # (B,6,Ld)
        y = F.interpolate(y, size=self.L, mode="linear", align_corners=False)
        return y.transpose(1, 2).contiguous()

    def forward(self, x_seq: torch.Tensor):
        x = self._down(x_seq)  # (B,Ld,6)
        B, Ld, _ = x.shape
        pos = self.pos(Ld, x.device, x.dtype)

        h = self.in_proj(x) + pos.unsqueeze(0)
        h = self.encoder(h)
        z = self.to_z(h.mean(dim=1))

        zD = self.from_z(z)
        ytok = pos.unsqueeze(0) + zD.unsqueeze(1)
        ytok = self.decoder(ytok)
        y = self.out_proj(ytok)
        y = self._up(y)
        return y, z


def make_model(args) -> nn.Module:
    if args.model == "mlp":
        return MLPContactAE(L=args.L, z_dim=args.z_dim, hidden=args.hidden, dropout=args.dropout)
    if args.model == "transformer":
        return TransformerContactAE(
            L=args.L,
            z_dim=args.z_dim,
            d_model=args.tfm_d_model,
            nhead=args.tfm_nhead,
            layers=args.tfm_layers,
            ffn=args.tfm_ffn,
            dropout=args.tfm_dropout,
            tfm_stride=args.tfm_stride,
        )
    raise ValueError(args.model)


# -------------------------
# Eval
# -------------------------

@torch.no_grad()
def eval_rec(model: nn.Module, dl: DataLoader, device: torch.device) -> tuple[float, float]:
    model.eval()
    raw_sum = 0.0
    scaled_sum = 0.0
    elems = 0

    for xb, sb in dl:
        xb = xb.to(device, non_blocking=True)                 # (B,L,6) normalized
        sb = sb.to(device, non_blocking=True).view(-1, 1, 1)  # (B,1,1) scale

        x_hat, _ = model(xb)

        raw_sum += float(F.smooth_l1_loss(x_hat, xb, reduction="sum").item())
        scaled_sum += float(F.smooth_l1_loss(x_hat * sb, xb * sb, reduction="sum").item())
        elems += int(xb.numel())

    model.train()
    denom = max(1, elems)
    return raw_sum / denom, scaled_sum / denom


def main():
    p = argparse.ArgumentParser()

    # Data
    p.add_argument("--real_dir", type=str, required=True,
                   help="Directory (or single .npz) for REAL sequences, each contains contact_points (N,2,3).")
    p.add_argument("--synthetic_path", type=str, default=None,
                   help="Optional directory (or single .npz) for SYN sequences, same format as REAL.")
    p.add_argument("--recursive", action="store_true")
    p.add_argument("--max_real_files", type=int, default=-1)
    p.add_argument("--max_syn_files", type=int, default=-1)
    p.add_argument("--L", type=int, default=256, help="Resampled length per sequence")

    # Split
    p.add_argument("--val_frac", type=float, default=0.1)
    p.add_argument("--val_frac_syn", type=float, default=None)

    # Model
    p.add_argument("--model", type=str, default="transformer", choices=["mlp", "transformer"])
    p.add_argument("--z_dim", type=int, default=64)

    # MLP params
    p.add_argument("--hidden", type=int, default=512)
    p.add_argument("--dropout", type=float, default=0.1)

    # Transformer params
    p.add_argument("--tfm_d_model", type=int, default=256)
    p.add_argument("--tfm_nhead", type=int, default=8)
    p.add_argument("--tfm_layers", type=int, default=4)
    p.add_argument("--tfm_ffn", type=int, default=1024)
    p.add_argument("--tfm_dropout", type=float, default=0.1)
    p.add_argument("--tfm_stride", type=int, default=1)

    # Train
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--epochs", type=int, default=2000)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--z_l2", type=float, default=1e-4)
    p.add_argument("--noise_std", type=float, default=0.01)
    p.add_argument("--eval_every", type=int, default=100)
    p.add_argument("--log_every", type=int, default=200)

    # Misc/output
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out_dir", type=str, default="contact_ae_model")

    args = p.parse_args()
    if args.val_frac_syn is None:
        args.val_frac_syn = args.val_frac

    seed_all(args.seed)
    device = torch.device(args.device)

    # Load REAL
    Xr, Sr = load_dataset_from_dir(args.real_dir, L=args.L, recursive=args.recursive, max_files=args.max_real_files)
    print(f"[REAL] X={tuple(Xr.shape)} scales={tuple(Sr.shape)} from={args.real_dir}")

    tr_idx_r, va_idx_r = split_train_val(int(Xr.shape[0]), args.val_frac, seed=args.seed)
    ds_real = TensorDataset(Xr, Sr)
    ds_real_tr = torch.utils.data.Subset(ds_real, tr_idx_r)
    ds_real_va = torch.utils.data.Subset(ds_real, va_idx_r)
    print(f"[REAL] split train={len(ds_real_tr)} eval={len(ds_real_va)} (val_frac={args.val_frac})")

    # Load SYN (optional)
    ds_syn_tr = None
    ds_syn_va = None
    if args.synthetic_path is not None and str(args.synthetic_path).strip() != "":
        Xs, Ss = load_dataset_from_dir(args.synthetic_path, L=args.L, recursive=args.recursive, max_files=args.max_syn_files)
        print(f"[SYN ] X={tuple(Xs.shape)} scales={tuple(Ss.shape)} from={args.synthetic_path}")

        tr_idx_s, va_idx_s = split_train_val(int(Xs.shape[0]), args.val_frac_syn, seed=args.seed + 1337)
        ds_syn = TensorDataset(Xs, Ss)
        ds_syn_tr = torch.utils.data.Subset(ds_syn, tr_idx_s)
        ds_syn_va = torch.utils.data.Subset(ds_syn, va_idx_s)
        print(f"[SYN ] split train={len(ds_syn_tr)} eval={len(ds_syn_va)} (val_frac_syn={args.val_frac_syn})")
    else:
        print("[SYN ] no synthetic_path provided")

    # Build loaders
    train_sets = [ds_real_tr] + ([ds_syn_tr] if ds_syn_tr is not None else [])
    ds_train = ConcatDataset(train_sets)

    dl_train = DataLoader(ds_train, batch_size=args.batch_size, shuffle=True, drop_last=True, pin_memory=True)
    dl_real_va = DataLoader(ds_real_va, batch_size=args.batch_size, shuffle=False, drop_last=False, pin_memory=True)
    dl_syn_va = None
    if ds_syn_va is not None:
        dl_syn_va = DataLoader(ds_syn_va, batch_size=args.batch_size, shuffle=False, drop_last=False, pin_memory=True)

    print(f"[MIX ] train_total={len(ds_train)} (REAL {len(ds_real_tr)} + SYN {0 if ds_syn_tr is None else len(ds_syn_tr)})")

    if args.model == "transformer" and args.L > 512 and args.tfm_stride == 1:
        print("WARNING: transformer full attention with L>512 can be heavy; consider --tfm_stride 2 or 4")

    # Model + opt
    model = make_model(args).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)

    os.makedirs(args.out_dir, exist_ok=True)
    run_name = f"{args.model}_L{args.L}_z{args.z_dim}" + ("_mix" if ds_syn_tr is not None else "_real")
    ckpt_best = os.path.join(args.out_dir, f"ae_best_{run_name}.pt")
    ckpt_last = os.path.join(args.out_dir, f"ae_last_{run_name}.pt")

    best_real_raw = float("inf")
    step = 0

    # Train loop
    model.train()
    for ep in range(args.epochs):
        for xb, _sb in dl_train:
            xb = xb.to(device, non_blocking=True)

            xb_in = xb
            if args.noise_std > 0:
                xb_in = xb + args.noise_std * torch.randn_like(xb)

            x_hat, z = model(xb_in)
            rec = F.smooth_l1_loss(x_hat, xb, reduction="mean")
            loss = rec + args.z_l2 * z.pow(2).mean()

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

            if ep % args.log_every == 0:
                print(f"[ep {ep:05d} step {step:06d}] loss={loss.item():.6f} rec={rec.item():.6f}")
            step += 1

        if (ep % args.eval_every) == 0:
            real_raw, real_scaled = eval_rec(model, dl_real_va, device)
            print(f"[ep {ep:05d}] REAL eval_raw={real_raw:.6f} eval_scaled={real_scaled:.6f}")

            if dl_syn_va is not None:
                syn_raw, syn_scaled = eval_rec(model, dl_syn_va, device)
                print(f"[ep {ep:05d}] SYN  eval_raw={syn_raw:.6f} eval_scaled={syn_scaled:.6f}")

            if real_raw < best_real_raw:
                best_real_raw = real_raw
                torch.save({"state_dict": model.state_dict(), "args": vars(args), "best_real_raw": best_real_raw}, ckpt_best)
                print(f"  saved best -> {ckpt_best} (best_real_raw={best_real_raw:.6f})")

    torch.save({"state_dict": model.state_dict(), "args": vars(args), "best_real_raw": best_real_raw}, ckpt_last)
    print("Saved:", ckpt_last)


if __name__ == "__main__":
    main()
