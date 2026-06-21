# Final Project — Franka Pick-and-Place with RL & IL

## 目錄結構

```
DT_Final/
├── README.md               ← 本文件
└── final_project/
    ├── scripts/
    │   ├── collect_demos.py       # IL demo 收集
    │   ├── skrl/
    │   │   ├── train.py           # RL 訓練
    │   │   └── play.py            # RL / 評估
    │   └── list_envs.py
    ├── source/final_project/      # 環境定義 (RL / IL L1~L3)
    ├── datasets/                  # IL demo HDF5
    └── logs/skrl/jetbot_nav/      # RL checkpoints
```

---

## 1. 環境設定

```powershell
# 進入 conda 環境
conda activate C:\env_isaaclab

# 切換到專案目錄
cd C:\Users\Orangebaby\Desktop\DT_Final\final_project

# 安裝 final_project 套件
python -m pip install -e .\source\final_project\

# 安裝 robomimic 套件
python -m pip install -e .\robomimic\

# 驗證環境是否正確（列出所有可用 task）
python .\scripts\list_envs.py

# 測試 zero agent（確認環境可以跑）
python .\scripts\zero_agent.py --task FinalProject-IL-L1-v0 --num_envs 1
```

---

## 2. 資料收集 (IL Demo Collection)

> 確認 rule 正確後加上 `--record` 才會儲存 HDF5

```powershell
# IL L3 — 收集 demo（含高度與旋轉隨機化，資料集可用於通用策略訓練）
python scripts/collect_demos.py --task FinalProject-IL-L3-v0 --num_envs 64 --num_episodes 500 --record --output datasets/il_l3.hdf5
```

---

## 3. 訓練

### RL 訓練（PPO via skrl）

```powershell
# RL L1
python scripts/skrl/train.py --task FinalProject-RL-L1-v0 --num_envs 64

# RL L2（含 yaw 隨機化）
python scripts/skrl/train.py --task FinalProject-RL-L2-v0 --num_envs 64

# RL L3（含高度 + yaw 隨機化）
python scripts/skrl/train.py --task FinalProject-RL-L3-v0 --num_envs 64
```

Checkpoint 儲存於：`logs/skrl/jetbot_nav/<timestamp>_ppo_torch/checkpoints/`

### IL 訓練（Diffusion Policy via Robomimic）

> 使用隨機性最高的 L3 示範資料集進行訓練，模型將能直接通用於 L1 與 L2。

```powershell
# IL L3 訓練 (Diffusion Policy, 300 epochs)
python scripts/robomimic/train.py \
    --config source/final_project/final_project/tasks/manager_based/final_project/agents/robomimic/diffusion_policy.json \
    --dataset datasets/il_l3.hdf5 \
    --name dp_l3_300epochs
```

訓練 loss curves 可用 TensorBoard 查看：

```powershell
tensorboard --logdir logs/dp/
```

---

## 4. 推論 / 評估 (Inference)

### RL 推論

```powershell
# RL L1
python scripts/skrl/play.py \
    --task FinalProject-RL-L1-v0 \
    --checkpoint logs/skrl/jetbot_nav/RL_L1_best/checkpoints/best_agent.pt \
    --num_envs 64

# RL L2
python scripts/skrl/play.py \
    --task FinalProject-RL-L2-v0 \
    --checkpoint logs/skrl/jetbot_nav/RL_L2_best/checkpoints/best_agent.pt \
    --num_envs 64

# RL L3（尚未完成訓練）
# python scripts/skrl/play.py \
#     --task FinalProject-RL-L3-v0 \
#     --checkpoint logs/skrl/jetbot_nav/RL_L3_best/checkpoints/best_agent.pt \
#     --num_envs 64
```

### IL 推論

> L1、L2、L3 評估皆使用同一個 L3 Diffusion Policy Checkpoint（因為 L3 環境隨機化程度最高，訓練出來的 Policy 具有最佳的泛化能力，能直接向下相容 L1 與 L2）。

```powershell
# IL L1 評估
python scripts/robomimic/play.py \
    --task FinalProject-IL-L1-v0 \
    --checkpoint logs/dp/dp_l3_300epochs/20260612161026/models/model_epoch_300.pth \
    --num_envs 64 \
    --num_rollouts 640 \
    --ddim

# IL L2 評估
python scripts/robomimic/play.py \
    --task FinalProject-IL-L2-v0 \
    --checkpoint logs/dp/dp_l3_300epochs/20260612161026/models/model_epoch_300.pth \
    --num_envs 64 \
    --num_rollouts 640 \
    --ddim

# IL L3 評估
python scripts/robomimic/play.py \
    --task FinalProject-IL-L3-v0 \
    --checkpoint logs/dp/dp_l3_300epochs/20260612161026/models/model_epoch_300.pth \
    --num_envs 64 \
    --num_rollouts 640 \
    --ddim
```

---

## 5. 結果總表

評估方式：每批 64 個環境同時測試，計算達標比例

| 方法 | Level | 測試筆數 | Position < 10cm | Heading < 15° | 兩者同時達成 | > 80% 達標 |
|------|-------|---------|----------------|--------------|------------|-----------|
| RL   | L1    | 64 × 3 批 | 100.00%        | 100.00%      | **100.00%** | ✅ |
| RL   | L2    | 64 × 3 批 | 99.48%         | 100.00%      | **99.48%**  | ✅ |
| RL   | L3    | —        | —              | —            | —          | ⬜ |
| IL (DP)| L1   | 64 × 1 批 | 87.50%         | 92.20%       | **87.50%** | ✅ |
| IL (DP)| L2   | 64 × 1 批 | 89.10%         | 87.50%       | **84.40%** | ✅ |
| IL (DP)| L3   | 64 (第10組) | 82.80%         | 93.80%       | **81.20%** | ✅ |

---

## 6. Domain Randomization 設定

| 項目 | L1 | L2 | L3 |
|------|----|----|-----|
| Source platform 高度 | 固定 | 固定 | 隨機 [0, 0.3m] |
| Target platform 高度 | 固定 | 固定 | 隨機 [0, 0.3m] |
| Target platform yaw | 固定 | 隨機 [−π, π] | 隨機 [−π, π] |
| Cube 初始位置 | 固定在 source | 固定在 source | 固定在 source |

---

## 備註

- RL 評估 log 格式：`[Eval Log] Batch size: 64 | Position Success (<10cm): X% | Heading Success (<15deg): X% | Both Success (Goal Reached): X%`
- IL demo 使用 heuristic state machine (9 states) 自動夾取方塊並放置至目標平台
- 訓練環境：NVIDIA GPU + Isaac Sim 5.1 + Isaac Lab 0.54.3
