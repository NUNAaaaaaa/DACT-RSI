# DACT-RSI

DACT 先规划一条走遍 100 座城市的路线。如果只能挑 10 座城市尝试调整顺序，RSI 能从过去的尝试中学会挑出更合适的城市吗？

**[实验展示网站 ↗](https://nunaaaaaaa.github.io/DACT-RSI/)**

## 运行实验

推荐使用 64 位 Python 3.12。首次运行需联网安装依赖。

- **Windows** 双击 `start.bat`
- **Linux** 在项目目录运行 `bash start.sh`

默认用 CPU 训练选点规则，并根据已有测试结果生成统计摘要和图表。

运行结束后，在 `output/` 中查看结果摘要 `results.txt` 和图表 `figures.pdf`。

<details>
<summary>用 GPU 重新搜索路线（可选）</summary>

在 Linux 下准备 NVIDIA 显卡、支持 CUDA 的 PyTorch、g++ 和 OpenMP，建议预留 20 GiB 磁盘空间。

运行 `bash start_gpu.sh`，结果保存在 `output-gpu/`。详细步骤见 `docs/search.md`，数据来源与许可见 `NOTICE.md`。

</details>
