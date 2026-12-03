# iWildCam 跨地点顺序复制实验

本项目把农场论文的核心 acquisition comparison 原样映射到 iWildCam：在固定训练集大小下，用当前新相机地点的 200 张图像替换 200 张既有 corpus 图像，然后只在下一个未见相机地点评估。

设计固定为两条互不重叠的四地点链，共 6 个 next-location transitions；每个地点按 camera sequence 划分 adaptation/evaluation，避免同一连拍序列泄漏。地点链只根据样本量、序列数和物种重叠自动确定，不使用任何模型结果。

## 目录

默认根目录：`/root/autodl-tmp/iwildcam_replication`

```text
data/iwildcam_v2.0/       WILDS-iWildCam v2.0
code/iwildcam_replication 本项目代码
design/                    冻结的地点链、样本清单和 SHA-256
features/                  一次性提取的 ResNet-50 特征
models/                    线性头和端到端 checkpoint
results/                   CSV、预测、bootstrap、图和报告
logs/                      运行日志
```

## 1. 激活环境并安装轻量依赖

```bash
export TASK_ROOT=/root/autodl-tmp/iwildcam_replication
source /root/miniconda3/etc/profile.d/conda.sh
conda activate "$TASK_ROOT/env"

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY

python -m pip install -r "$TASK_ROOT/code/iwildcam_replication/requirements.txt" \
  -i https://mirrors.aliyun.com/pypi/simple

python - <<'PY'
import torch, torchvision
print(torch.__version__, torchvision.__version__)
print(torch.cuda.is_available(), torch.cuda.get_device_name(0))
PY
```

## 2. 下载有标签的 iWildCam v2.0

不要下载 40.6 GB 的 unlabeled bundle。

```bash
export TASK_ROOT=/root/autodl-tmp/iwildcam_replication
mkdir -p "$TASK_ROOT/cache" "$TASK_ROOT/data/iwildcam_v2.0"

if ! command -v aria2c >/dev/null; then
  apt-get update -qq
  apt-get install -y aria2
fi

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY

aria2c -c -x 16 -s 16 -k 1M --file-allocation=none \
  -d "$TASK_ROOT/cache" \
  -o iwildcam_v2.0.tar.gz \
  'https://huggingface.co/datasets/pangwei/wilds-iwildcam/resolve/78b5e7d858adb01cb5661c7b5f8666a4e91be2cb/iwildcam_v2.0.tar.gz'

tar -xzf "$TASK_ROOT/cache/iwildcam_v2.0.tar.gz" \
  -C "$TASK_ROOT/data/iwildcam_v2.0"

test -f "$TASK_ROOT/data/iwildcam_v2.0/RELEASE_v2.0.txt"
test -f "$TASK_ROOT/data/iwildcam_v2.0/metadata.csv"

du -sh "$TASK_ROOT/data/iwildcam_v2.0"
sha256sum "$TASK_ROOT/data/iwildcam_v2.0/metadata.csv"

# 验证成功后释放约 12 GB 压缩包空间
rm "$TASK_ROOT/cache/iwildcam_v2.0.tar.gz"
```

如果 Hugging Face 直连完全不动，只在这一个下载终端执行 `source /etc/network_turbo` 后重试；下载结束后重新 `unset` 六个 proxy 变量。

## 3. 运行冻结设计、特征实验和汇总

建议在 tmux 中运行，以免浏览器断线终止任务。

```bash
tmux new -s iwildcam
```

进入 tmux 后：

```bash
export TASK_ROOT=/root/autodl-tmp/iwildcam_replication
export PROJECT_DIR="$TASK_ROOT/code/iwildcam_replication"
source /root/miniconda3/etc/profile.d/conda.sh
conda activate "$TASK_ROOT/env"

bash "$PROJECT_DIR/run_pipeline.sh"
```

退出但保持后台运行：按 `Ctrl+B`，松开，再按 `D`。恢复：

```bash
tmux attach -t iwildcam
```

第一阶段依次执行：

1. 仅使用 WILDS 原始 `train/id_val/id_test` 所属地点；不碰官方 OOD `val/test` 地点。
2. 按 sequence 哈希把候选地点拆成 adaptation/evaluation。
3. 冻结两条互不重叠的四地点链和 12,000 张 corpus 图像。
4. 保存 `design.json`、完整 universe manifest 和 SHA-256。
5. 对相关图像一次性抽取 ImageNet ResNet-50 448 px 特征。
6. 在每个等量 baseline/swap recipe 上训练 3 个随机种子的线性头。
7. 在 6 个下一个未见地点上计算 accuracy、target-core macro recall 和 macro F1。
8. 以 camera sequence 为 bootstrap 单位生成 95% 区间。

如果 `prepare` 明确报告不足 8 个合格地点或无法组成两条链，可以在任何模型运行前把地点预算降为 100：

```bash
python "$PROJECT_DIR/iwildcam_replication.py" prepare \
  --task-root "$TASK_ROOT" \
  --budget 100 \
  --corpus-size 12000 \
  --val-size 2000

bash "$PROJECT_DIR/run_pipeline.sh"
```

一旦 `design/design.json` 已经产生并开始看模型结果，就不要用 `--force` 重选地点。

主结果看：

```bash
cat "$TASK_ROOT/results/linear_report.md"
column -s, -t < "$TASK_ROOT/results/linear_edge_summary.csv" | less -S
```

## 4. 端到端复核

只有在线性阶段完成并确认没有程序错误后运行。它事先固定为每条链的第一个 transition，不根据线性结果挑最漂亮的 transition。

```bash
tmux new -s iwildcam-ft

export TASK_ROOT=/root/autodl-tmp/iwildcam_replication
export PROJECT_DIR="$TASK_ROOT/code/iwildcam_replication"
source /root/miniconda3/etc/profile.d/conda.sh
conda activate "$TASK_ROOT/env"

bash "$PROJECT_DIR/run_finetune.sh"
```

这一步从相同的 ImageNet ResNet-50 权重开始，全网络训练 6 epochs，两个预先指定的 transition、3 seeds。共同的 corpus baseline 会按 recipe hash 复用，因此共训练 9 个而不是 12 个模型。

监控：

```bash
watch -n 3 nvidia-smi
tail -f "$TASK_ROOT/logs/05_finetune.log"
```

## 5. 结果判据

在查看模型结果之前固定：

- 主指标：target-core macro recall。
- 每个 transition 的效应：三种 seed 下 `swap - baseline` 的均值。
- 跨地点复制：6 个 transition 中 swap 获胜的数量。
- 区间：在目标地点内按 camera sequence 成组 bootstrap 2,000 次。
- 端到端确认：两条链预先固定的首个 transition；不按线性结果筛选。

如果 6 个线性 transition 多数为正，且两个端到端 transition 方向一致，就可以写成跨任务、跨地点的支持性复制。若端到端结果方向不一致，应如实写成表征层证据，不能声称完整训练机制已复制。

## 6. 打包并下载结果

实例释放会清空数据，因此完成后立刻打包代码、设计和结果；无需备份 25 GB 数据集。

```bash
export TASK_ROOT=/root/autodl-tmp/iwildcam_replication

tar -czf "$TASK_ROOT/iwildcam_results_bundle.tar.gz" \
  -C "$TASK_ROOT" \
  code design results logs

ls -lh "$TASK_ROOT/iwildcam_results_bundle.tar.gz"
```

通过 JupyterLab 文件浏览器下载 `iwildcam_results_bundle.tar.gz` 后，确认本地可以解压，再关机或释放实例。

