# DACT-RSI

走遍 100 座城市，只能挑 10 座尝试调整访问顺序。DACT 先规划路线，RSI 再根据过去的尝试改进选点规则。这样能少走多少路？

**[实验展示网站 ↗](https://nunaaaaaaa.github.io/DACT-RSI/)**

## 运行实验

推荐使用 64 位 Python 3.12。首次运行需联网安装依赖。

- **Windows** 双击 `start.bat`
- **Linux** 在项目目录运行 `bash start.sh`

默认使用 CPU，基于已有路线记录训练选点规则，并用已保存的测试结果计算统计量。运行后打开 `output/`，查看结果摘要 `results.txt` 和图表 `figures.pdf`。

<details>
<summary>用 GPU 重新搜索路线（可选）</summary>

在 Linux 下准备 NVIDIA 显卡、支持 CUDA 的 PyTorch、g++ 和 OpenMP，建议预留 20 GiB 磁盘空间。

运行 `bash start_gpu.sh`，结果保存在 `output-gpu/`。详细步骤见 `docs/search.md`，数据来源与许可见 `NOTICE.md`。

</details>
