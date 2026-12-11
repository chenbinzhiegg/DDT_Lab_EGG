# DDT_Lab 中文说明

> 本文件是 [DDT_Lab](https://github.com/DDTRobot/DDT_Lab) 的中文使用说明，英文原版见 [README.md](./README.md)。
>
> 本机已按 Ubuntu 22.04 + RTX 5070 Laptop 8 GB + Isaac Sim 5.1 + Isaac Lab 2.3.2 配置并验证通过。

---

## 1. 项目是什么

`DDT_Lab` 是 DDTRobot 官方的 **Isaac Lab 版 NP3O 训练仓库**，用于训练轮足机器人行走策略：

- 机器人：**D1**（四轮足）、**D1H**（双足轮腿，8 DoF）、**Tita**（双足轮腿）
- 地形：平地 `Flat`、崎岖 `Rough`
- 算法：**NP3O**（BarlowTwins 自监督 + 约束 PPO + 特权 critic）
- 输出：PyTorch checkpoint、TorchScript、ONNX
- 下游：ONNX 可直接对接 `DDT_ros2_control_EGG` 的 `rl_controller`，在 MuJoCo / Gazebo / Webots 或真机上运行

与旧仓库 `DDT_RL_egg`（Isaac Gym Preview 4）相比，本仓库使用新一代 Isaac Lab（Isaac Sim / USD / PhysX 5），环境接口为 Gymnasium Manager-based。

---

## 2. 本机已验证环境

| 组件 | 版本 / 路径 |
|------|-------------|
| 操作系统 | Ubuntu 22.04.5 LTS |
| GPU | NVIDIA GeForce RTX 5070 Laptop GPU，8 GB |
| 显卡驱动 | 580.196.07（CUDA 13.0） |
| Isaac Sim | 5.1.0 |
| Isaac Lab | 2.3.2（`isaaclab` 扩展 0.54.4） |
| Isaac Lab 路径 | `/home/egg/Tools/IsaacLab` |
| Conda 环境 | `env_isaaclab`，Python 3.11.17 |
| PyTorch | 2.7.0+cu128 |
| ONNX / ONNX Runtime | onnx 1.23.2 / onnxruntime 1.32.0 |
| TensorBoard | 2.21.0 |
| 本仓库 | `/home/egg/DDT_ALL/DDT_Lab_EGG`（main，提交 `701a49c`） |
| 机器人资产 | `ddt_ros2_control/urdfs`（本地复制 D1 / D1H / Tita 描述包，24 MB） |

### 本机已完成的配置

1. **修复 Isaac Lab editable 安装路径**
   原环境指向 `/home/egg/IsaacLab`，但仓库已移动到 `/home/egg/Tools/IsaacLab`，导致 `import isaaclab` 失败。已对 `isaaclab`、`isaaclab_assets`、`isaaclab_contrib`、`isaaclab_mimic`、`isaaclab_rl`、`isaaclab_tasks` 重新执行 `pip install --no-deps -e`。
2. **安装 ddt_lab**
   `python -m pip install --no-deps -e source/ddt_lab`
3. **本地复制机器人 URDF**
   `cp -r` 了 `d1_description`、`d1h_description`、`tita_description` 到 `ddt_ros2_control/urdfs/`，与 `DDT_ros2_control_EGG` 完全解耦，不再依赖软链。
4. **新增 D1H 任务**
   新增 `robots/d1h/`（flat/rough/Play 共 4 个任务）与 `DDT_D1H_CFG` 资产配置，动作维度 8、观测维度 33。
5. **修复 D1 事件配置**
   `d1/rough_env_cfg.py` 中 3 处 `body_names=".*_base_link"` 与 URDF 的 `base_link` 不匹配，已改为 `base_link`（本地未提交）。
6. **修复 conda 激活脚本**
   `env_isaaclab/etc/conda/activate.d/setenv.sh` 原来引用不存在的 `/home/egg/unitree_rl_lab/unitree_rl_lab.sh`，并留空 `ISAACLAB_PATH`；已改为指向 `/home/egg/Tools/IsaacLab`。
7. **安装 onnxruntime**
   用于本地检查导出的 ONNX 输入输出与推理是否正常。

---

## 3. 目录结构

```
DDT_Lab/
├── scripts/
│   ├── np3o/train.py          # 训练入口
│   ├── np3o/play.py           # 推演 + 自动导出 ONNX
│   ├── list_envs.py           # 列出已注册任务
│   ├── zero_agent.py          # 零动作冒烟测试
│   └── random_agent.py        # 随机动作冒烟测试
├── source/ddt_lab/
│   ├── ddt_lab/algorithms/np3o/       # NP3O、Actor-Critic、Runner
│   ├── ddt_lab/assets/ddt_robot.py    # D1 / D1H / Tita 的 ArticulationCfg
│   ├── ddt_lab/managers/cost_manager.py
│   └── ddt_lab/tasks/manager_based/locomotion/
│       ├── mdp/                       # 观测、奖励、成本、事件、课程
│       └── robots/{d1,d1h,tita}/      # 环境配置与训练超参
├── ddt_ros2_control/urdfs/    # 本地复制的 D1 / D1H / Tita URDF 与 mesh
├── logs/                      # 训练输出（gitignored）
└── README.md / README_zh.md
```

---

## 4. 任务列表

| 任务 ID | 机器人 | 地形 |
|---------|--------|------|
| `DDT-Velocity-Flat-D1-v0` | D1 | 平地 |
| `DDT-Velocity-Rough-D1-v0` | D1 | 崎岖 |
| `DDT-Velocity-Flat-D1H-v0` | D1H | 平地 |
| `DDT-Velocity-Rough-D1H-v0` | D1H | 崎岖 |
| `DDT-Velocity-Flat-Tita-v0` | Tita | 平地 |
| `DDT-Velocity-Rough-Tita-v0` | Tita | 崎岖 |

每个任务都有对应的 `*-Play-v0` 版本，默认 50 个环境、关闭域随机化，用于可视化。

> D1H 是双足轮腿构型（FL/FR 各 3 个腿关节 + 1 个轮关节），奖励在 D1 基础上增加了基座高度、姿态和站距约束，并按双足重新调整了权重。

---

## 5. 快速开始

### 5.1 激活环境

```bash
conda activate env_isaaclab
cd /home/egg/DDT_ALL/DDT_Lab_EGG
```

### 5.2 检查任务注册

```bash
python -u scripts/list_envs.py
```

应输出 12 个 `DDT-*` 任务（D1 / D1H / Tita 各 4 个）。加 `-u` 是因为 Isaac Sim 关闭时会丢弃未刷新的 stdout。

### 5.3 环境冒烟测试

`zero_agent.py` 会一直运行，按 `Ctrl+C` 结束；看到 observation/action space 即说明环境创建成功。

```bash
timeout 120 python -u scripts/zero_agent.py \
  --task=DDT-Velocity-Flat-D1-v0 --num_envs 4 --headless
```

D1 平地的观测/动作空间（已实测）：

```
policy: (num_envs, 10, 57)   # 10 步历史 × 57 维本体感知
critic: (num_envs, 60)
priv:   (num_envs, 36)
action: (num_envs, 16)
```

D1H 平地（已实测）：

```
policy: (num_envs, 10, 33)   # 10 步历史 × 33 维本体感知
critic: (num_envs, 36)
priv:   (num_envs, 18)
action: (num_envs, 8)
```

### 5.4 开始训练

```bash
# D1 平地
python -u scripts/np3o/train.py \
  --task=DDT-Velocity-Flat-D1-v0 \
  --num_envs 4096 --headless

# D1 崎岖
python -u scripts/np3o/train.py \
  --task=DDT-Velocity-Rough-D1-v0 \
  --num_envs 4096 --headless

# Tita 平地
python -u scripts/np3o/train.py \
  --task=DDT-Velocity-Flat-Tita-v0 \
  --num_envs 4096 --headless

# D1H 平地
python -u scripts/np3o/train.py \
  --task=DDT-Velocity-Flat-D1H-v0 \
  --num_envs 4096 --headless

# D1H 崎岖
python -u scripts/np3o/train.py \
  --task=DDT-Velocity-Rough-D1H-v0 \
  --num_envs 4096 --headless
```

常用参数：

| 参数 | 说明 |
|------|------|
| `--num_envs` | 并行环境数，默认配置为 4096 |
| `--max_iterations` | 覆盖配置中的总迭代数 |
| `--headless` | 不渲染，训练时必须加 |
| `--device` | 默认 `cuda:0` |
| `--experiment_name` | 覆盖日志目录名 |
| `--seed` | 随机种子 |

### 5.5 8 GB 显存配置建议

本机实测：

- **4096 环境**：D1 单轮 2.31 s，D1H 单轮 2.18 s（均为 98,304 步）
- 1024 环境：单轮 1.76 s（24,576 步）
- 256 环境：单轮约 1.7–2.1 s（6,144 步）

因此默认 4096 可以直接用。若同时开着浏览器、Isaac Sim GUI 或其他占用显存的程序出现 OOM，按 `4096 → 2048 → 1024` 逐级降低即可。

### 5.6 恢复训练

```bash
python -u scripts/np3o/train.py \
  --task=DDT-Velocity-Flat-D1-v0 \
  --num_envs 4096 --headless \
  --resume \
  --load_run ".*" \
  --load_checkpoint "model_.*\.pt"
```

---

## 6. 监控训练

```bash
tensorboard --logdir logs/np3o
```

浏览器打开 `http://localhost:6006`。

重点指标：

| 指标 | 健康表现 |
|------|----------|
| `Train/mean_reward` | 持续上升后趋于平稳 |
| `Policy/mean_noise_std` | 从约 1.0 缓慢下降，不塌到 0 |
| `Loss/surrogate` | 小幅负值 |
| `Loss/mean_imitation_loss` | 下降，说明 BarlowTwins 在收敛 |
| `Mean episode cost_*` | 逐步下降 |

日志目录结构：

```
logs/np3o/<experiment_name>/<日期_时间>/
├── model_<iter>.pt
├── params/env.yaml
├── params/agent.yaml
├── git/*.diff
└── events.out.tfevents...
```

---

## 7. 推演与导出 ONNX

### 7.1 推演

```bash
python -u scripts/np3o/play.py \
  --task=DDT-Velocity-Flat-D1-Play-v0
```

默认自动加载 `logs/np3o/d1_flat/` 下最新 checkpoint；也可显式指定：

```bash
python -u scripts/np3o/play.py \
  --task=DDT-Velocity-Flat-D1-Play-v0 \
  --checkpoint /绝对路径/model_5000.pt
```

### 7.2 只导出、不推演

```bash
python -u scripts/np3o/play.py \
  --task=DDT-Velocity-Flat-D1H-Play-v0 \
  --export_policy \
  --export_dir /tmp/d1h_export \
  --headless
```

导出内容：

```
/tmp/d1h_export/
├── policy.pt     # TorchScript
└── policy.onnx   # ONNX（opset 13）
```

### 7.3 ONNX 接口（已实测）

| 机器人 | 输入 `nn_input0` | 输入 `nn_input1` | 输出 `nn_output` |
|--------|------------------|------------------|------------------|
| D1 | `(1, 57)` | `(1, 10, 57)` | `(1, 16)` |
| D1H | `(1, 33)` | `(1, 10, 33)` | `(1, 8)` |

`nn_input0` 是当前时刻本体感知，`nn_input1` 是 10 步历史缓冲，输出是关节动作均值。

> 注意：输入 batch 固定为 1。若部署端需要其他 batch，需重新导出。

本地验证推理（以 D1H 为例）：

```python
import onnxruntime as ort
import numpy as np

s = ort.InferenceSession("policy.onnx", providers=["CPUExecutionProvider"])
y = s.run(None, {
    "nn_input0": np.zeros((1, 33), dtype=np.float32),
    "nn_input1": np.zeros((1, 10, 33), dtype=np.float32),
})[0]
print(y.shape)  # (1, 8)
```

---

## 8. 与 ROS 2 部署仓库对接

训练侧的 ONNX 与 `DDT_ros2_control_EGG` 的 `FSMState_RL` 双输入推理完全对应。D1 部署配置为：

```yaml
num_obs: 57
num_actions: 16
history_len: 10
```

对接步骤：

1. 备份原模型：
   ```bash
   cd /home/egg/DDT_ALL/DDT_ros2_control_EGG
   cp controller/rl_controller/config/d1/flat.onnx \
      controller/rl_controller/config/d1/flat.onnx.bak
   ```
2. 替换模型：
   ```bash
   cp /tmp/d1_export/policy.onnx \
      controller/rl_controller/config/d1/flat.onnx
   ```
3. 确认 `controller/rl_controller/config/d1/controllers.yaml` 中的 `policy_path`、`num_obs`、`num_actions`、`history_len` 与训练配置一致。
4. 运行 MuJoCo sim2sim：
   ```bash
   ros2 launch rl_controller sim_mujoco.launch.py robot:=d1
   ```

> 部署仓库里原有的 `flat_lab.onnx` 就是该 Isaac Lab 链路导出的模型，可作为接口对照。

### 8.1 D1H 对接

D1H 训练侧接口：

```yaml
num_obs: 33
num_actions: 8
history_len: 10
default_joint_angles: [0.0, 0.8, -1.5, 0.0, 0.0, 0.8, -1.5, 0.0]
```

对接步骤：

1. 把导出的 `policy.onnx` 复制到部署仓库：
   ```bash
   cp /tmp/d1h_export/policy.onnx \
      /home/egg/DDT_ALL/DDT_ros2_control_EGG/controller/rl_controller/config/d1h/flat_lab.onnx
   ```
2. 在 `config/d1h/controllers.yaml` 的 `rl_policy_names` 中加入 `rl_flat_lab`，并新增对应条目：
   ```yaml
   rl_flat_lab:
     policy_path: config/d1h/flat_lab.onnx
     output_name: "nn_output"
     num_obs: 33
     num_actions: 8
     history_len: 10
     default_joint_angles: [0.0, 0.8, -1.5, 0.0, 0.0, 0.8, -1.5, 0.0]
     joint_kp: [40.0, 40.0, 40.0, 10.0, 40.0, 40.0, 40.0, 10.0]
     joint_kd: [1.2, 1.2, 1.2, 0.6, 1.2, 1.2, 1.2, 0.6]
     action_scales: [0.25, 0.5, 0.5, 5.0, 0.25, 0.5, 0.5, 5.0]
   ```
   > 训练侧腿部动作尺度为 hip 0.25、thigh/calf 0.5，轮速 5.0。部署仓库原有的 `rl_flat` 轮速尺度是 0.5，对应旧 Isaac Gym 模型，不能直接复用给本仓库的新策略。
3. 运行：
   ```bash
   ros2 launch rl_controller sim_mujoco.launch.py robot:=d1h
   ```

---

## 9. 本机验证记录（2026-12-11）

| 项目 | 命令 | 结果 |
|------|------|------|
| 任务注册 | `python -u scripts/list_envs.py` | 12 个任务正常列出 |
| D1 平地环境 | `zero_agent.py --num_envs 4` | 观测/动作空间正确 |
| D1 平地训练 | `train.py --num_envs 4096 --max_iterations 1` | 通过，单轮 2.31 s |
| D1 崎岖训练 | `train.py --num_envs 256 --max_iterations 1` | 通过 |
| D1H 平地训练 | `train.py --num_envs 4096 --max_iterations 1` | 通过，单轮 2.18 s |
| D1H 崎岖训练 | `train.py --num_envs 256 --max_iterations 1` | 通过，单轮 2.03 s |
| Tita 平地训练 | `train.py --num_envs 256 --max_iterations 1` | 通过 |
| Tita 崎岖训练 | `train.py --num_envs 256 --max_iterations 1` | 通过 |
| ONNX 导出（D1） | `play.py --export_policy` | 输入 `(1,57)` + `(1,10,57)`，输出 `(1,16)` |
| ONNX 导出（D1H） | `play.py --export_policy` | 输入 `(1,33)` + `(1,10,33)`，输出 `(1,8)` |
| ONNX 推理 | onnxruntime 零输入 | 通过，输出 `(1,16)` |

---

## 10. 已知问题与注意事项

1. **D1 的 `.*_base_link` 补丁**
   官方 `d1/rough_env_cfg.py` 中 3 处 `body_names=".*_base_link"` 无法匹配当前 URDF 的 `base_link`，会导致环境创建报错。本机已改为 `base_link`，改动未提交；同步上游时注意保留。

2. **运行时加 `python -u`**
   Isaac Sim 关闭时可能直接退出，未刷新的 stdout 会丢失。`list_envs.py` 不加 `-u` 可能看不到任务表格。

3. **D1H 是新加的任务**
   资产、flat/rough 配置和 12 个任务的注册均已在本地完成并通过训练验证；奖励权重参考 D1/Tita 与 D1H 原始配置做了双足适配，实际步态效果仍需按训练曲线调参。部署时注意 8.1 节的轮速动作尺度。

4. **上游 README 的克隆命令已过时**
   原文写的是 `git clone https://github.com/DDTRobot/DDT_Lab/tree/np3o`，但远程没有 `np3o` 分支；直接克隆 `main` 即可。

5. **机器人资产路径**
   `source/ddt_lab/ddt_lab/assets/ddt_robot.py` 中 `DDT_MODEL_DIR` 解析为 `<仓库根>/ddt_ros2_control/urdfs`。本机已把 D1 / D1H / Tita 的描述包复制到该目录，与 `DDT_ros2_control_EGG` 无依赖；换机器时同样复制这三个目录即可。

6. **首次启动较慢**
   Isaac Sim 启动和 URDF→USD 转换需要几十秒，属正常现象。

7. **训练日志会占用空间**
   `logs/` 会持续增长；不需要的历史实验可手动删除。该目录已被 `.gitignore` 忽略。

---

## 11. 常见问题

**Q: `ModuleNotFoundError: No module named 'isaaclab'`**

检查 `env_isaaclab` 中 editable 安装是否指向 `/home/egg/Tools/IsaacLab`：

```bash
python -c "import isaaclab; print(isaaclab.__file__)"
```

若仍指向 `/home/egg/IsaacLab`，在 `env_isaaclab` 中重新安装：

```bash
cd /home/egg/Tools/IsaacLab
for p in isaaclab isaaclab_assets isaaclab_contrib isaaclab_mimic isaaclab_rl isaaclab_tasks; do
  python -m pip install --no-deps -e source/$p
done
```

**Q: `FileNotFoundError` / 找不到 URDF**

确认资产目录存在：

```bash
ls ddt_ros2_control/urdfs
ls ddt_ros2_control/urdfs/d1_description/urdf/robot.urdf
ls ddt_ros2_control/urdfs/d1h_description/urdf/robot.urdf
ls ddt_ros2_control/urdfs/tita_description/urdf/robot.urdf
```

**Q: 显存不足**

降低 `--num_envs`，关闭 Isaac Sim GUI、浏览器和其他 GPU 程序，并确认使用 `--headless`。

**Q: 训练很慢 / GPU 没跑满**

检查 `nvidia-smi` 是否使用 RTX 5070；确认没有误用 CPU。训练启动日志中会打印 `cuda:0` 与 GPU 信息。

**Q: 推演时找不到 checkpoint**

`play.py` 默认查找 `logs/np3o/<experiment_name>/`。若日志目录被删除，需要用 `--checkpoint` 指定模型路径。

---

## 12. 参考

- 官方仓库：<https://github.com/DDTRobot/DDT_Lab>
- Isaac Lab 文档：<https://isaac-sim.github.io/IsaacLab/>
- 部署仓库：`/home/egg/DDT_ALL/DDT_ros2_control_EGG`
- Isaac Gym 旧训练仓库：`/home/egg/DDT_ALL/DDT_RL_egg`
- 项目解析文档：`/home/egg/DDT_ALL/DDT_ALL_项目解析.md`
