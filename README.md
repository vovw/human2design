# Generating Robot Hands from Human Demonstrations

Code release for the paper **[Generating Robot Hands from Human Demonstrations](https://arxiv.org/abs/2606.20549)**
([project page](https://yswhynot.github.io/generating-robot-hands/)).

We generate tree-structured robot hands (thumb + index) that reproduce human fingertip
motion using the same simple controller employed after fabrication: inverse kinematics on
target fingertip positions. The framework produces both a high-DoF fully actuated
generalist hand and low-DoF task-specific hands with spatial four-bar (Bennett) mimic
joints, and exports one-piece 3D-printable meshes with print-in-place joints.

The release contains four components:

1. **Design optimization (gradient descent)** — `script/ktree_rotbnt_offsetfix.py`
2. **Low-DoF hand generation with a learned actor** — `script/load_conditional_actor.py`
   (uses the shipped checkpoints), plus training code `script/conditional_best_actor.py`
   and `script/train_latent.py`
3. **Mesh (STL) generation** — `design_gen/finger_gen_offset.py` for mimic-joint hands,
   `script/ktree_to_urdf.py` + `design_gen/treemesh_gen.py` for fully actuated hands
4. **Hardware control** — `hand_control/` drives a fabricated hand on Feetech STS/SMS
   bus servos (e.g. STS3215)

## Installation

Python ≥ 3.10 with a CUDA-capable GPU (the optimization and the actor run on GPU).

```bash
pip install -r requirements.txt
pip install -e .            # makes the `script` and `design_gen` packages importable
```

`python-fcl` is required by `trimesh` for the mesh collision checks.

## Data

The demonstration data is **not** included. Place per-sequence `.npz` files under
`data/oakink_contact_tip/` (relative to the repo root), one file per trajectory,
containing at least:

- `contact_points`: `(T, 2, 3)` float — thumb and index fingertip positions (meters) in
  the wrist frame, per frame.

We extracted these from [OakInk](https://oakink.net/) right-hand sequences (file names
ending in `_rh_contact`). Any data source with the same format works. A synthetic example
trajectory (thumb circle + index square, used in the paper) is included at
`script/tools/synthetic_circle_square.npz`; see `script/tools/generate_squarecircle.py`
for how to create your own.

Scripts resolve bare directory names under `data/` by default. Pass `--data_dir` (or
`--traj_dir` for the actor trainer) with either a bare name like `oakink_contact_tip` or
an absolute/relative path to point at your own trajectory folder.

`--seq_name` is the trajectory file name without the `.npz` extension. For example, for
the dataset file
`data/oakink_contact_tip/scene_01__A008++seq__6803df6444210e558b06__2023-04-23-11-33-27_rh_contact.npz`:

```bash
--seq_name scene_01__A008++seq__6803df6444210e558b06__2023-04-23-11-33-27_rh_contact
```

When using `--contact_file_path` (e.g. for the synthetic trajectory), `--seq_name` is
only used to name the output, so any short label works, e.g.
`--seq_name synthetic_circle_square`.

Optimized designs are saved to `data/<out_dir>/` as
`<seq>_seed<seed>_tree<tree>_mimic<mimic>_loss<loss>_conv<converged>.npz`, e.g.
`synthetic_circle_square_seed42_tree1-2-2_mimic0101_loss43.0460_conv209.npz`. These
design files are the input to the mesh generators.

## Actuators

The servo a hand is built around is not just a CAD detail: it sets how close two links
may pass and how short a link may be while still hosting a motor. Those bounds feed
directly into the design optimization, so a design optimized for one servo can
physically interfere if a larger one is dropped in.

Profiles live in `script/motors.py` and are selected with `--motor` on every stage:

| Profile | Servo | Body (mm) | Mass | Stall torque | Bus |
|---|---|---|---|---|---|
| `xl330` (default) | Dynamixel XL330-M288-T | 34 × 20 × 26 | 18 g | 0.52 N·m @ 5 V | Dynamixel 2.0 |
| `sts3215` | FeeTech STS3215 (12 V) | 45.2 × 24.7 × 35 | 55 g | 2.94 N·m @ 12 V | Feetech STS |

```bash
python -m hand_control.cli motors      # list profiles with their provenance
```

`xl330` is the default and reproduces the paper's numbers exactly — its bounds *are*
the constants the released hands were fabricated with. Selecting it changes nothing
about existing commands.

**On the derived numbers.** Each profile separates published datasheet values (body
envelope, mass, torque, horn spline, bus parameters) from *derived* ones (the
optimization bounds and printable-joint dimensions). Only the XL330's derived values
are validated by fabrication; the STS3215's are ratio-scaled from that baseline by body
dimension (width ×1.235, length ×1.329). Print one joint and check the fit before
committing to a full hand. Every field can be overridden in `script/motors.py`.

The chosen profile is recorded in the design `.npz`, so `ktree_to_urdf.py`,
`finger_gen_offset.py` and the control tools all pick it up automatically. Pass
`--motor` again only to override.

## 1. Design optimization (gradient descent)

`ktree_rotbnt_offsetfix.py` jointly optimizes the hand morphology (link lengths, joint
axes, mimic parameters) and per-frame joint angles to track the fingertip trajectory of
a sequence. The tree structure is given as `root-branch1-branch2` joint counts, and the
mimic array marks which joints are passively coupled to their parent (one 0/1 digit per
non-root joint). Its output `.npz` is what both mesh generators and the actor pipeline
consume.

Fully actuated 6-DoF hand (tree `1-2-3`, no mimic joints), here on the included
synthetic trajectory:

```bash
cd script
python ktree_rotbnt_offsetfix.py \
    --seq_name synthetic_circle_square \
    --contact_file_path tools/synthetic_circle_square.npz \
    --tree_struct 1-2-3 --mimic_arr 00000 \
    --steps 20000 --save
```

For a dataset sequence, drop `--contact_file_path` and use the file name as
`--seq_name`, e.g.
`--seq_name scene_01__A008++seq__6803df6444210e558b06__2023-04-23-11-33-27_rh_contact`.
For optimizing the design on the entire dataset, use `--seq_name all`. I recommend around 50000 steps and smaller learning rate for the entire dataset.

Low-DoF hand with mimic joints:

```bash
python ktree_rotbnt_offsetfix.py \
    --seq_name synthetic_circle_square \
    --contact_file_path tools/synthetic_circle_square.npz \
    --tree_struct 1-2-2 --mimic_arr 0101 \
    --steps 20000 --save
```

Useful flags: `--seed -1` (random seed per run), `--out_dir` (subfolder of `data/`),
`--data_dir` (trajectory folder; default `oakink_contact_tip` under `data/`),
`--contact_file_path` to point at an arbitrary trajectory file (e.g.
`tools/synthetic_circle_square.npz`) instead of a dataset sequence.

To sweep the optimization over many random sequences (this is how we generated designs
at scale), use the batch script:

```bash
./run_experiments.sh
```

## 2. Low-DoF hand generation with the actor

Searching low-DoF mimic designs from scratch is slow, so we train a
trajectory-conditioned actor that proposes hand designs and initial joint angles. At
generation time the actor's proposal warm-starts a small CEM search, and the best sample
is refined with a final long gradient-descent run.

The checkpoints we use are included:

- Actor: `script/runs_ckpt_cond_actor_dir/cond_best_actor_1-2-2_0101_dir_k8_instep500_2026-02-24_19-22-13_seed42_std1.0_final.pt`
- Contact-trajectory latent encoder: `script/contact_ae_model/ae_best_mlp_L512_z128_mix.pt`

Generate a 3-DoF hand (tree `1-2-2`, mimic `0101`) for a dataset sequence:

```bash
cd script
python load_conditional_actor.py \
    --actor_ckpt runs_ckpt_cond_actor_dir/cond_best_actor_1-2-2_0101_dir_k8_instep500_2026-02-24_19-22-13_seed42_std1.0_final.pt \
    --latent_ckpt contact_ae_model/ae_best_mlp_L512_z128_mix.pt \
    --seq_name scene_01__A008++seq__6803df6444210e558b06__2023-04-23-11-33-27_rh_contact \
    --gpu_ids 0 1 2 3 --procs_per_gpu 4 \
    --episodes 1000 --k_samples 8 --inner_steps 500 --design_lr 0.005 \
    --tree_struct 1-2-2 --mimic_arr 0101
```

For a synthetic/custom trajectory, add
`--contact_file_path tools/synthetic_circle_square.npz`. The resulting design `.npz` is
written to `data/ktree_rotbnt/` (override with `--out_dir`).

### Retraining (optional)

Train the contact-trajectory autoencoder used as the actor's context encoder:

```bash
python train_latent.py \
    --real_dir ../data/oakink_contact_tip \
    --synthetic_path <dir_with_synthetic_npz> \
    --model mlp --L 512 --z_dim 128
```

Train the actor (samples a random trajectory each episode, evaluates K design proposals
in parallel with the inner-loop optimization + collision check, and regresses towards the
best sample):

```bash
python conditional_best_actor.py \
    --traj_dir oakink_contact_tip \
    --gpu_ids 0 1 2 3 --procs_per_gpu 4 \
    --tree_struct 1-2-2 --mimic_arr 0101 \
    --episodes 5000 --k_samples 8 --inner_steps 500 --fixed_std 1.0 \
    --latent_ckpt contact_ae_model/ae_best_mlp_L512_z128_mix.pt
```

`--traj_dir` accepts a bare name under `data/` or a full path to your trajectory folder.
## 3. Mesh (STL) generation

### Mimic-joint hands

`finger_gen_offset.py` converts an optimized mimic design into a printable mesh: each
mimic joint is realized as a spatial four-bar Bennett linkage solved from the optimized
joint axes and mimic ratios, and print-in-place revolute joints are added. It also
reports self-collisions of the generated linkage.

```bash
cd design_gen
python finger_gen_offset.py \
    --input ../data/ktree_rotbnt/<design>.npz \
    --max_J 6 --use_idx 0 --verbose
```

This writes `finger.stl`. `--use_idx` selects which frame's joint angles the mesh is
posed at (or `random`); `--test_fk` cross-checks the mesh against the kinematic-tree
forward kinematics.

### Fully actuated hands

First convert the design to a URDF, then render the printable mesh from it:

```bash
cd script
python ktree_to_urdf.py --input ../data/ktree_rotbnt/<design>.npz --output kinematic_tree.urdf

cd ../design_gen
python treemesh_gen.py --urdf ../script/kinematic_tree.urdf --out tree.stl --motor sts3215
```

`ktree_to_urdf.py` reads the actuator from the design file and writes the servo's real
mass, inertia and torque/velocity limits into the URDF. `treemesh_gen.py` takes
`--motor` explicitly, since a URDF does not carry the profile — pass the same one the
design was optimized with.

For the fully actuated hands, each joint is a simple disk in the generated mesh. The user needs to align the designated motor holder (eg Dynamixel XL330) to that disk in a CAD software (eg Fusion 360). For the mimic hands, the passive joints have print-in-place joints, but they also need to be cleaned up in CAD software so that the joints do not fuse. Specifically, the meshes need to be cut with the outer wall of the cylinder and only keep the outer part of the links. Example Fusion files are provided in `designs/`.

The `designs/` Fusion files (`motor_holder.f3z`, `motor_horn.f3d`) are modelled for the
XL330. Building an STS3215 hand needs an STS3215 holder — the generated disk gives you
the mating plane and axis, but the holder itself is still CAD work.

## 4. Driving a fabricated hand

`hand_control/` talks to Feetech STS/SMS bus servos (the STS3215 among them) over a
USB-TTL half-duplex adapter. It implements the wire protocol directly on `pyserial`, so
no vendor SDK is needed:

```bash
pip install pyserial          # or: pip install -e ".[control]"
```

Only non-mimic joints are actuated. A mimic joint is driven mechanically through its
Bennett linkage, so it gets no servo — commanding one would fight the linkage. The
actuated set is read from the design's `mimic_arr`, not assumed.

```bash
# 1. Find the servos and check they are alive
python -m hand_control.cli scan --port /dev/tty.usbserial-XXXX

# 2. Generate a config: assigns servo IDs to the actuated joints
python -m hand_control.cli setup --design data/ktree_rotbnt/<design>.npz --out hand.json

# 3. Set each servo's ID to match hand.json, then record the zero pose.
#    Torque is released so the hand can be back-driven by hand.
python -m hand_control.cli calibrate --port PORT --config hand.json

# 4. Move to the design's zero configuration
python -m hand_control.cli home --port PORT --config hand.json --yes

# 5. Replay the optimized trajectory
python -m hand_control.cli replay --port PORT --config hand.json \
    --design data/ktree_rotbnt/<design>.npz --hz 30 --yes
```

Anything that moves hardware requires `--yes`: a wrong `home_counts` or `direction` in
`hand.json` will drive the hand into its own linkage. Commands that map outside the
servo's 0–4095 count range are refused rather than wrapped. `replay` reaches the first
pose and settles before starting the clock, so it never opens with a full-speed jump.

The same pieces are usable directly:

```python
from hand_control.hand import HandConfig, HandController

with HandController(HandConfig.load("hand.json"), "/dev/tty.usbserial-XXXX") as hand:
    hand.verify()             # servos present, and the expected model
    hand.enable_torque()
    hand.move_to(angles_rad)  # one sync-write, so joints start together
    print(hand.read_angles()) # passive joints come back NaN
```

Torque is released on exit. `hand_control/feetech.py` is a standalone STS/SMS bus
driver (`read`/`write`/`sync_write`/`ping`/`scan`) if you want to build something else
on top.

## Visualization (optional)

`script/visualize_contacts_warp.py` renders a contact trajectory together with an
optimized design as an animated USD file using NVIDIA Warp: the design is replayed as
an articulated kinematic tree (boxes for links, spheres for fingertips) tracking the
contact-point spheres frame by frame.

It needs two extra packages. Note the version pin — `warp.sim` was removed from Warp
in v1.10:

```bash
pip install "warp-lang<1.10" usd-core
```

Visualize an optimized design. Here `--seq_name` is the *design* file name inside
`data/<seq_dir>/`, without the `.npz` extension (default `--seq_dir` is
`ktree_rotbnt`). For example, for a design optimized on the synthetic trajectory and
saved as `data/ktree_rotbnt/synthetic_circle_square_seed42_tree1-2-2_mimic0101_loss43.0460_conv209.npz`:

```bash
cd script
python visualize_contacts_warp.py \
    --seq_name synthetic_circle_square_seed42_tree1-2-2_mimic0101_loss43.0460_conv209 \
    --contact_file_path tools/synthetic_circle_square.npz \
    --ktree --save_usd contact_visualization.usd
```

For a design optimized on a dataset sequence, `--contact_file_path` can be omitted —
the trajectory is loaded from `data/oakink_contact_tip/<seq_name up to _seed>.npz`
(i.e. the sequence the design was optimized on):

```bash
python visualize_contacts_warp.py \
    --seq_name scene_01__A008++seq__6803df6444210e558b06__2023-04-23-11-33-27_rh_contact_seed42_tree1-2-2_mimic0101_loss2.1004_conv300 \
    --ktree --save_usd contact_visualization.usd
```

Omit `--ktree` to render only the contact trajectory. For OakInk sequences, pass
`--oakink_dir` pointing at the OakInk-v2 dataset root to also render the manipulated
object meshes; otherwise objects are skipped.

The output `.usd` animation can be opened in usdview, NVIDIA Omniverse, or Blender.

## Citation

```bibtex
@article{yi2026generating,
  title  = {Generating Robot Hands from Human Demonstrations},
  author = {Yi, Sha and Hansen, Nicklas and Bai, Xueqian and
            Sferrazza, Carmelo and Tolley, Michael T. and Wang, Xiaolong},
  year   = {2026},
  url    = {https://arxiv.org/abs/2606.20549}
}
```
