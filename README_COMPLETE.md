# BTP Tier-1 Upgrade — Complete Model (All Phases)

This package implements the full Tier-1 blueprint on top of your existing
`environment.py` (physics + reward logic kept **unchanged** — verified
compatible). Run everything outside this sandbox (local machine / Colab /
Kaggle), since training needs PyTorch + a GPU is recommended but not
required for the BTP scale.

---

## 1. What to install

```bash
# Core (Phase 1-3)
pip install torch --index-url https://download.pytorch.org/whl/cu121   # or cpu build, see note below
pip install stable-baselines3[extra] sb3-contrib gymnasium opencv-python matplotlib seaborn

# Phase 4 (optional but recommended for thesis)
pip install optuna wandb
```

**PyTorch note**: if you don't have an NVIDIA GPU, just run
`pip install torch` (CPU build). Training is still feasible at BTP scale —
expect ~6-10x slowdown vs GPU but the parallel envs (item #10) largely
compensate.

**One-time W&B setup** (Phase 4, optional):
```bash
wandb login   # paste your API key from wandb.ai/authorize
```

**Optuna** uses a local SQLite file (`optuna_bead.db`) by default — no
account needed.

### Files you already have (unchanged, keep as-is)
- `environment.py` — physics sim, contour loading, reward function
- `ppo_agent.py`, `train.py`, `evaluate.py` — your original NumPy
  implementation (keep for ablation baseline / comparison)
- `Beadsimulation.py` — Panda3D 3D visualiser (no change needed)
- image files: `path1.jpeg`, `path2.jpeg`, `path3.jpeg`, `Circle.jpeg`, etc.

### New files in this package
| File | Phase | Purpose |
|---|---|---|
| `bead_gym_env.py` | 1 | Gymnasium wrapper, 14D obs, discrete actions |
| `train_sb3.py` | 1 | PPO (clip, entropy anneal, Adam, parallel envs) |
| `callbacks.py` | 1/3 | Entropy annealing + curriculum callback |
| `bead_gym_env_continuous.py` | 2 | Continuous 2D action env + reward norm/shaping |
| `train_sac.py` | 2 | SAC with continuous actions |
| `curriculum.py` | 3 | Stage 1-4 curriculum VecEnv wrapper |
| `train_recurrent_ppo.py` | 3 | RecurrentPPO (LSTM) + curriculum |
| `path_reward.py` | 3/4 | Fréchet distance + DTW metrics |
| `optuna_sweep.py` | 4 | Hyperparameter sweep (lr, ε, β, hidden_dim, γ) |
| `train_with_wandb.py` | 4 | W&B-logged PPO/SAC training |
| `evaluate_sb3.py` | 1 | Eval for PPO models |
| `evaluate_all.py` | all | Unified eval for PPO/SAC/RecurrentPPO + Fréchet/DTW |
| `ablation_study.py` | thesis | Runs baseline→+clip→+entropy→+parallel, reports Δcoverage |

---

## 2. Recommended run order

### Phase 1 — PPO baseline upgrade (1-2 weeks of compute, but each run is fast)
```bash
python train_sb3.py --image path1.jpeg --timesteps 2000000 --n_envs 8 --use_subproc
python evaluate_sb3.py --model ppo_sb3_model.zip --image path1.jpeg --episodes 20
```

### Phase 2 — Continuous SAC
```bash
python train_sac.py --image path1.jpeg --timesteps 1000000 --n_envs 8 --use_subproc
python evaluate_all.py --algo sac --model sac_bead_model.zip --image path1.jpeg --episodes 20
```

### Phase 3 — Curriculum + LSTM (RecurrentPPO)
```bash
# Curriculum requires single-process DummyVecEnv (no --use_subproc)
python train_recurrent_ppo.py --curriculum --timesteps 2000000 --n_envs 4
python evaluate_all.py --algo recurrent_ppo --model recurrent_ppo_bead.zip --image path3.jpeg --episodes 20 --path_metrics
```

### Phase 4 — Hyperparameter sweep + tracking
```bash
python optuna_sweep.py --image path1.jpeg --trials 30 --timesteps_per_trial 200000

# Apply best params from optuna_sweep output to train_with_wandb.py args, then:
python train_with_wandb.py --algo ppo --image path1.jpeg --timesteps 2000000 --n_envs 8 --use_subproc
```

### Ablation study (for thesis writeup)
```bash
python ablation_study.py --image path1.jpeg --timesteps_per_run 200000 --seeds 0 1 2
```
This produces `ablation_results.json` with mean/std coverage per
configuration and the Δ improvement from each upgrade — drop this
directly into your thesis results table.

---

## 3. Monitoring

```bash
tensorboard --logdir ./tb_logs
```

If using `train_with_wandb.py`, runs also appear on wandb.ai under the
`bead-tracing-btp` project (configurable via `--project`).

---

## 4. Expected outcomes (from blueprint targets)

| Metric | Before | After (Tier-1 target) |
|---|---|---|
| Path coverage | ~80% | 95-98% |
| Success rate | ~90% | 98%+ |
| Convergence | ~100 epochs | 30-50 ep equivalent |
| Training speed | baseline | 6-10x (parallel envs) |
| Curve smoothness | discrete, jagged | smooth (continuous action) |
| Multi-stroke images | poor | supported (LSTM + curriculum) |

---

## 5. Hardware guidance

- **Phase 1 (PPO, MLP)**: CPU is fine. 8 parallel envs, 2M steps ≈
  1-3 hours on a modern CPU.
- **Phase 2 (SAC)**: more sample-hungry; GPU helps but CPU works for
  BTP-scale (1M steps ≈ 2-5 hours CPU).
- **Phase 3 (LSTM)**: GPU strongly recommended (LSTM forward/backward is
  slow on CPU); otherwise reduce `--n_envs` and `--timesteps`.
- **Phase 4 (Optuna)**: run trials with reduced `--timesteps_per_trial`
  (100k-200k) — it's about *relative* ranking, not final performance.

---

## 6. Next step after running this

Once you have results from each phase (especially the ablation study),
share the numbers and we'll write up the research paper: methodology
(blueprint → implementation mapping), experimental setup, results tables/
figures from `ablation_results.json` and TensorBoard/W&B exports, and
discussion/limitations.
