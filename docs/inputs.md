# 数据与权重

| 文件或目录 | 含义 |
|---|---|
| `assets/tsp_100_10000.pkl` | DACT 官方 10,000 个 TSP100 实例，每座城市有两个坐标 |
| `assets/tsp100-epoch-195.pt` | DACT 第195轮 TSP100 预训练权重，推理时冻结 |
| `assets/independent_tsp100.npy` | 独立测试集，10,000 × 100 × 2。按 search/validation/storage.py 中 PCG64 固定协议生成 |
| `training/input/c/train/` | 开发集256组的地图、搜索路线及修改历史，供规则训练使用 |
| `training/input/p8/` | 开发集评价缓存 |
| `data/E/`、`data/F/` | 原报告的公开及独立测试逐图记录，供 CPU 复算 |
| `work-gpu/official/runs/formal/` | 本次官方地图搜索的路线、评分、决策记录 |
| `work-gpu/validation/formal/` | 本次独立测试集的地图和路线 |
| `output-gpu/run-*/sources.json` | 两组搜索编号及用于绘图的各输入文件 SHA-256 |

官方地图和权重来自 [VRP-DACT](https://github.com/yining043/VRP-DACT/tree/new_version)。完整压缩包已包含这两个文件。通过 Git 获取项目时，GPU 搜索程序会自动下载缺少的文件。也可以把 [地图](https://github.com/yining043/VRP-DACT/blob/new_version/datasets/tsp_100_10000.pkl) 和 [权重](https://github.com/yining043/VRP-DACT/blob/new_version/pretrained/tsp100-epoch-195.pt) 放入 `assets/`，保留原文件名。

独立测试集由固定随机种子生成。每个实例包含100座城市，坐标在单位正方形内均匀采样。生成方法见 `search/validation/storage.py`。

公开仓库默认忽略 `assets/`、运行目录和原始轨迹。[来源与许可](../NOTICE.md)
