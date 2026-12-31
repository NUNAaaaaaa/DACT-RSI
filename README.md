# DACT-RSI

[查看实验网页 ↗](https://nunaaaaaaa.github.io/DACT-RSI/) · [RSI 工作流程](https://nunaaaaaaa.github.io/DACT-RSI/#method) · [实验结果](https://nunaaaaaaa.github.io/DACT-RSI/#quality)

在100座城市的旅行商问题中，DACT 先搜索路线，RSI 再根据路线反馈调整选点规则。实验比较两种做法。递归采集用更新后的规则收集下一轮经验，固定采集始终用同一套规则收集经验。两种方法都保留历史记录。

## 运行

推荐使用64位 Python 3.12。解压后，Windows 用户双击 `start.bat`，Linux 用户在项目目录运行 `bash start.sh`。首次安装依赖需要联网。

如果已有 Python 环境，也可以直接运行

```bash
python -m pip install -r requirements.txt
python run.py
```

默认使用 CPU。程序根据开发集的路线记录重新训练选点规则，再用两个测试集已保存的逐图结果计算缩短率和置信区间。这个过程无需显卡，也不会重新执行 DACT 搜索。

## 查看结果

首次运行的结果保存在 `output/`。再次运行时，程序会在其中新建以日期和时间命名的文件夹。

| 文件 | 内容 |
|---|---|
| `results.txt` | 独立测试集上两种采集策略的平均缩短率差和逐图比较 |
| `figures.pdf` | 报告图2、图5至图10 |
| `tables/` | 路线长度、方法间差异、训练顺序和训练轮数的统计表 |
| `training/` | 本次训练的规则更新记录和开发集结果 |
| `figures/`、`panels/` | PNG、SVG 和 PDF 格式的整图与分图 |

![两种采集策略在公开测试集和独立测试集上的缩短率差](docs/primary.png)

在独立测试集上，DACT 搜索1,000步时，递归采集的平均缩短率比固定采集高0.000250个百分点。搜索500步时，差值的95%置信区间包含零。

[统计方法](docs/protocol.md) · [图表说明](docs/figures.md) · [数据与权重](docs/inputs.md)

## 在 Linux 上重新搜索路线

需要 NVIDIA 显卡、支持 CUDA 的 PyTorch、g++ 和 OpenMP。建议预留20 GiB磁盘空间。

```bash
bash start_gpu.sh
```

程序用开发集的已有路线训练规则，再从城市坐标和预训练权重出发，对两个测试集各10,000张地图重新搜索和评分。结果保存在 `output-gpu/`。中断后在原目录执行同一命令，可以复用已完成的批次。

[搜索与评分](docs/search.md) · [来源与许可](NOTICE.md)
