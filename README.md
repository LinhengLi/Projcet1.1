# V1.14–V1.18 独立项目

整理日期为 2026 年 12 月 7 日。双击根目录的 index.html 进入五个版本的首页。V1.14–V1.17 的回放资源、地球纹理和数据随项目保存。V1.18 提供算法设计及参数配置。

## 目录

| 目录 | 内容 |
|---|---|
| 可视化页面/v1_14 至 v1_17 | 页面、数据和图形资源 |
| 可视化页面/v1_18 | 算法设计阅读入口 |
| 可视化页面/v1_5 | 冻结逐帧输入、物理参数和来源参考 |
| 可视化页面/v1_6/land.geojson | 地球轮廓来源 |
| scripts | 当前版本生成、校准和验证脚本及公共代码 |
| src/qv_sim | 仿真公共模块 |
| em-situational-system-main | 必要后端物理源码、场景和轨道输入 |
| experiments | 业务参数、人口来源、速率配置及 GNN 配置 |
| results/feeder_v1_17 | 720 帧 CTS 动作、计算结果及验证记录 |
| results/traffic_v1_15_calibration.json | 需求校准中间数据 |
| 研究进展 | V1.18 设计说明 |
| requirements.txt | 整理时的 Python 依赖版本 |
| package_manifest.json | 文件来源、大小和 SHA256 清单 |

## Python 环境

页面回放直接使用浏览器。复算使用 Python 3.11 及以上，建议与原运行环境保持一致。在本目录执行以下命令。

    python -m venv .venv
    .venv/Scripts/python.exe -m pip install -r requirements.txt
    .venv/Scripts/python.exe -m pip install --no-deps -e .

## 当前版本复算入口

以下命令在本目录执行。

    .venv/Scripts/python.exe scripts/run_feeder_v1_14.py
    .venv/Scripts/python.exe scripts/build_feeder_globe_v1_14.py
    .venv/Scripts/python.exe scripts/run_traffic_v1_15.py
    .venv/Scripts/python.exe scripts/validate_traffic_v1_15.py
    .venv/Scripts/python.exe scripts/build_combined_v1_16.py
    .venv/Scripts/python.exe scripts/run_cts_v1_17.py --workers 4
    .venv/Scripts/python.exe scripts/validate_cts_v1_17.py

需求倍率保存在 experiments/traffic_v1_15/demand_parameters.json。修改校准目标后可运行 scripts/calibrate_traffic_v1_15.py，然后依次重建 V1.15–V1.17。

CTS 运行器复用 results/feeder_v1_17/frame_*.json 检查点。需要应用新业务或新物理参数时，先将该结果目录重命名备份，再运行 CTS，保证新的逐帧结果覆盖完整时段。

scripts 中的早期版本文件用于当前入口的函数导入。独立包支持上面列出的入口。历史记录中的来源路径和哈希保留原始实验溯源含义，验证脚本可以在本目录重新产生当前包的记录。

## 模型口径

V1.14–V1.17 使用一致的离散时隙、星地关联和频率窗口。V1.17 保留原始与 CTS 双曲线，聚合馈电失效率分别约为 1.538% 和 0.182%。校准后的两小时业务满足率约为 63.16%。

V1.18 处于设计阶段，设计与配置定义 25 个候选动作和 90 个 EPFD 保护条件。

## 整理与完整性

本目录采用复制整理。清单记录复制文件的原始相对路径和哈希，新建首页、使用说明和整理后的验证记录标记为包内文件。重新运行生成脚本或验证脚本后，输出文件的哈希可能发生变化。

## V1.18 算法源码

V1.18 的轻量 GNN、约束分配、训练和 V1.17 场景评估入口已写入本项目。目标设备为 RTX 3050 Ti 4 GB 和 32 GB 内存。安装、准备数据、训练及评估命令见 [V1.18 运行说明](V1.18_运行说明.md)。源码本次按要求交付，目标设备负责运行验证和训练。
