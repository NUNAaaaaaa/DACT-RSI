# 端到端执行与单独运行

在 Linux CUDA 环境中，从根目录执行 `bash start_gpu.sh` 即可串联训练、搜索、分析和绘图。该流程使用 work-gpu 和 output-gpu。

以下内容仅供单独调试和导入原始轨迹，使用另一套目录 work。单独调用 build 或 full 始终读取历史测试结果。

# 从 DACT 搜索轨迹复算

统计、绘图、演示和规则重训均可跳过本页。以下命令以仓库根目录为起点。使用独立的 Linux 环境，准备 Python 3.12、NumPy、g++、OpenMP。新搜索另需支持 CUDA 的 PyTorch。原实验使用 RTX 4090、Python 3.12.7、NumPy 2.1.3 和 PyTorch 2.5.0+cu124。官方搜索启动器在预检失败时可能联网安装依赖。请先检查 GPU 环境与可用磁盘。

## 获取上游输入

在有权使用对应文件的前提下，执行以下两种方式之一。第一种从上游下载，第二种从本地文件夹读取。

```bash
python run.py fetch
# 或
python run.py fetch --source /path/to/VRP-DACT
```

[来源和 SHA-256](../search/shared/official_sources.json) 中的 datasets/tsp_100_10000.pkl 与 pretrained/tsp100-epoch-195.pt 也可平放在同一文件夹。下载地址跟随上游分支，内容变化会中止校验。请保留出错文件供核查，勿绕过校验。独立验证仅使用旧地图进行测速和校准，评价坐标按冻结协议另行生成。

## 新搜索

```bash
python run.py prepare
(cd work/official && python -B runner.py check)
(cd work/validation && bash start.sh check && bash start.sh selftest)
```

以上检查通过后按需要选择任务。单卡上请逐项运行，等待一个任务完成再开始下一项。下列命令会启动后台计算。

```bash
# 官方地图，原协议
(cd work/official && bash start.sh run)
(cd work/official && bash start.sh status)
# 独立地图，搜索和分析
(cd work/validation && bash start.sh all)
(cd work/validation && bash start.sh status)
```

在对应目录执行 `bash start.sh log` 查看进度，结果保存在各自的 download 目录。独立地图仅运行 `bash start.sh` 时只执行搜索。官方地图任务完成后，可再执行以下命令分析 B 方案。

```bash
python run.py prepare --target exploration
test ! -e work/exploration/formal && cp -r work/official/runs/formal work/exploration/formal && (cd work/exploration && bash run.sh)
```

## 持有原始轨迹时跳过 GPU

先完成 fetch。以下两组命令可独立运行，仅适用于原归档。导入命令核对 ZIP 摘要，拒绝覆盖已有 formal 目录。

```bash
python run.py attach --target exploration --raw /path/to/P17D1_raw.zip
(cd work/exploration && bash run.sh)
python run.py attach --target validation --raw /path/to/P17F_raw.zip
(cd work/validation && bash start.sh analyze)
```

官方探索输出位于 work/exploration/results。独立复验在后台分析，可用 status 查看进度。搜索代码或环境有变化时，先备份工作目录，再用新副本运行。prepare 会复用已通过本地清单检查的工作目录。不同硬件、批量和随机流可能产生不同的路线。新输出与 data 中的归档分开保存，默认统计始终读取归档。
