# AWaVO 仿真复现

按 Wang、Qian、Boyle 的 [ICML 2024 论文](https://proceedings.mlr.press/v235/wang24bf.html) 重建。基于 [awavo-imple 的 5145bf6](https://github.com/Alex-yanranwang/AWaVO/tree/5145bf6b41fd8331061828a0498c5ff3fc63ed77/awavo) 开发。代码可运行，两种实现均做了四任务、每任务 10 种子的实验。**尚未复现图 3 的数值。** 见[复现报告](REPORT.zh-CN.md)、[全部汇总](evidence/metrics.md)和[每个种子的结果](evidence/seeds.csv)。

## 快速运行

从包含本文件的目录执行。本机工作区已有独立 Python 环境，可直接运行第一条命令。demo 只验证训练、保存和加载。

```bash
bash run.sh demo
bash run.sh train --env cartpole --estimator gae --episodes 1400 --seed 0
bash run.sh eval --ckpt runs/cartpole/seed0/selected.pt --episodes 32
```

在新机器上，建议使用 Python 3.12。仅运行 Gym 任务时可将下方依赖文件换为 requirements.txt 并省去 guard 扩展。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-guard.txt
python -m pip install -e '.[test,guard]'
bash run.sh demo
```

安装后也可用 `awavo-train`、`awavo-eval`、`awavo-study` 或 `python -m awavo.scripts.train`。项目脚本会自动设置源码和 GUARD 的搜索路径。自定义解释器可设置 `AWAVO_PYTHON`。训练输出默认放在 `runs/<env>/seed<seed>/`，重复运行同一个目录会更新文件。比较方法时请使用不同的 `--logdir`。

## 先选择实现

- `--estimator direct` 用于核查论文算法 1、2 和公式 8。包括离散动作枚举或连续动作梯度、经验分位分布的 W1、有限候选上的后验采样。输入网络、更新频率、后验近似等实现选择见报告。
- `--estimator gae` 是默认的工程变体，采用有裁剪的策略梯度、广义优势估计、分位数 Huber 损失和摊销推断。在两项 Gym 实验中的表现更好。引用结果时请保留方法名。

```bash
bash run.sh train --env acrobot --estimator direct --entropy 0.03 --episodes 1000 --logdir runs/direct-local
bash run.sh train --env acrobot --estimator gae --entropy 0.03 --episodes 1000 --logdir runs/gae-local
bash run.sh train --help
```

## Walker 与 Drone

完整压缩包带有官方 GUARD 的运行子集和上游 MIT 许可证。仅从 Git 检出本项目时，先用以下命令准备固定版本。可加 `--checkout /path/to/guard` 从已有克隆提取。

```bash
test -f guard-runtime/SOURCE || python tools/prepare_guard.py
bash run.sh train --env guard-walker --rollouts 2 --episodes 16 --eval-every 8 --eval-episodes 8 --test-episodes 12
bash run.sh train --env guard-drone --rollouts 2 --episodes 16 --eval-every 8 --eval-episodes 8 --test-episodes 12
TEST_GUARD=1 bash run.sh test
```

使用官方 [GUARD 5f62eb7](https://github.com/intelligent-control-lab/guard/tree/5f62eb77fee4e90eea0bd89fba2c2a57fa225774)。默认任务为 `Goal_Walker_8Hazards` 和 `Goal_Drone_8Hazards`。可通过 `--guard-task` 选择上游配置表内同机器人的其他任务。上游引擎依赖旧版 Gym，导入时可能显示维护提示。直接使用安装后的 CLI 时，先执行

```bash
export PYTHONPATH="$PWD/guard-runtime/safe_rl_envs:$PWD/guard-runtime${PYTHONPATH:+:$PYTHONPATH}"
```

## 运行全部实验

下列命令每组运行 40 次训练。默认按种子 0–9 执行。用 `--tasks cartpole acrobot` 可只跑 Gym，或用 `--seeds 0 1` 做小规模检查。汇总程序会检查两种方法的四任务十种子结果是否齐全。

```bash
bash run.sh study --jobs 4 --estimator gae --logdir runs/repeat/gae
bash run.sh study --jobs 4 --estimator direct --logdir runs/repeat/direct
bash run.sh summarize runs/repeat --out runs/repeat/summary
```

GUARD 目前每个种子仅跑 16 回合，通常不足以学会导航。可在 study 命令加 `--tasks guard-walker guard-drone --guard-episodes 8000 --eval-every 200` 检验另一种横轴解释，建议单独指定输出目录。这是约 400 万步每种子每任务的扩展实验，本次未执行。单次训练的 `--total-steps` 与 `--episodes` 二选一，步数模式在达到预算后完成当前批次，精确步数见日志。

## 核验交付的模型

本机目录及完整压缩包中的 `runs/verified` 包含两组训练的权重和原始数据。纯 Git 版本只保存汇总和逐种子表。验证程序读取选中模型及最终模型，在独立测试集上对比所有回报、时长、成本和达标率字段。数值容差为 rtol=1e-6、atol=1e-7，跨设备或跨库版本可能产生差异。

```bash
bash run.sh eval --ckpt runs/verified/gae/cartpole/seed0/selected.pt --episodes 32
bash run.sh verify runs/verified/gae/cartpole/seed0
bash run.sh verify runs/verified/*/*/seed*
bash run.sh summarize runs/verified --out runs/recomputed
```

每次运行保留以下文件。

| 文件 | 用途 |
|---|---|
| `config.json` | 参数、任务、预算、训练种子和软件版本 |
| `train.csv` | 每批累计实际交互步数、更新方向、损失、回报和各项成本 |
| `validation.csv` | 周期性独立验证，含折扣和未折扣成本 |
| `selected.pt`、`final.pt` | 策略网络、价值网络及配置。用于评估，不含训练优化器及回放状态 |
| `results.json` | 训练前、最终及验证选中模型的测试统计 |

旧分支的启动参数和模型结构有所变化。原来的随机预热、逐步回放及单切片配置不再适用，0.1 的权重不能直接加载。请用 `--help` 查看当前参数。
