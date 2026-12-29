# AWaVO 仿真实验

[论文](https://proceedings.mlr.press/v235/wang24bf.html) · [复现记录](REPORT.zh-CN.md) · [测试指标](evidence/metrics.md) · [逐种子数据](evidence/seeds.csv)

PyTorch 实现，支持 Gymnasium 的 CartPole、Acrobot 和 GUARD 的 Walker、Drone。基于 [awavo-imple 的 5145bf6](https://github.com/Alex-yanranwang/AWaVO/tree/5145bf6b41fd8331061828a0498c5ff3fc63ed77/awavo) 开发。两种估计方法分别在四个任务上运行了 10 个种子，结果与论文图 3 仍有差异。

## 安装

在仓库根目录执行以下命令。实验环境为 Python 3.12。

```bash
cd awavo
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e '.[test]'
```

## 训练与评估

`demo` 运行 16 个 CartPole 回合，保存并重新加载模型。完整训练的日志和权重默认写入 `runs/<env>/seed<seed>/`。使用不同的 `--logdir` 可以保留同一任务和种子的多次运行结果。

```bash
bash run.sh demo
bash run.sh train --env cartpole --estimator gae --episodes 1400 --seed 0
bash run.sh eval --ckpt runs/cartpole/seed0/selected.pt --episodes 32
```

命令行入口为 `awavo-train`、`awavo-eval` 和 `awavo-study`。`run.sh` 自动设置源码和 GUARD 的搜索路径，可通过 `AWAVO_PYTHON` 指定解释器。

## 策略更新

- `--estimator direct` 用于核查论文算法 1、2 和公式 8。包括离散动作枚举或连续动作梯度、经验分位分布的 W1、有限候选上的后验采样。输入网络、更新频率、后验近似等实现选择见报告。
- `--estimator gae` 是默认的工程变体，采用有裁剪的策略梯度、广义优势估计、分位数 Huber 损失和摊销推断。在两项 Gym 实验中的表现更好。

```bash
bash run.sh train --env acrobot --estimator direct --entropy 0.03 --episodes 1000 --logdir runs/direct-local
bash run.sh train --env acrobot --estimator gae --entropy 0.03 --episodes 1000 --logdir runs/gae-local
bash run.sh train --help
```

## Walker 与 Drone

安装额外依赖并准备固定版本的 GUARD。已有本地克隆时，`tools/prepare_guard.py` 支持 `--checkout /path/to/guard`。

```bash
python -m pip install -r requirements-guard.txt
python -m pip install -e '.[test,guard]'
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

## 检查点复评

Git 仓库保存汇总和逐种子表。下列示例使用实验归档中的 `runs/verified`，也可替换为重新训练得到的目录。验证程序读取选中模型及最终模型，在独立测试集上对比所有回报、时长、成本和达标率字段。数值容差为 rtol=1e-6、atol=1e-7，跨设备或跨库版本可能产生差异。

```bash
bash run.sh eval --ckpt runs/verified/gae/cartpole/seed0/selected.pt --episodes 32
bash run.sh verify runs/verified/gae/cartpole/seed0
bash run.sh verify runs/verified/*/*/seed*
bash run.sh summarize runs/verified --out runs/recomputed
```

## 输出文件

| 文件 | 用途 |
|---|---|
| `config.json` | 参数、任务、预算、训练种子和软件版本 |
| `train.csv` | 每批累计实际交互步数、更新方向、损失、回报和各项成本 |
| `validation.csv` | 周期性独立验证，含折扣和未折扣成本 |
| `selected.pt`、`final.pt` | 策略网络、价值网络及配置。用于评估，不含训练优化器及回放状态 |
| `results.json` | 训练前、最终及验证选中模型的测试统计 |

版本 0.2 更改了模型结构和训练参数，无法直接加载 0.1 的权重。当前参数见 `bash run.sh train --help`。
