# Triple-N V4 训练数据

默认训练数据位于 [triple_n_v4/responses_single_units.pt](triple_n_v4/responses_single_units.pt)，将 1,000 张自然图像与 501 个 V4 single units（`UnitType == 1`）的平均响应对齐。图片按需从 `D:\本科四年\Triple-N\data\others\StimuliNNN` 读取。

## 本地数据盘点

| 猕猴 | 全部 Processed session | 全部 Processed 单元 | V4 session | V4 单元 |
|---|---:|---:|---:|---:|
| M1 | 35 | 17,368 | 5 | 1,213 |
| M2 | 11 | 5,619 | 0 | 0 |
| M3 | 22 | 12,589 | 0 | 0 |
| M4 | 15 | 9,076 | 4 | 2,640 |
| M5 | 7 | 2,851 | 0 | 0 |
| 合计 | 90 | 47,503 | 9 | 3,853 |

| Session | 猕猴 | V4 探针位置开区间 | MAT 单元总数 | V4 单元 | 单单元 | 多单元活动 | 非胞体 |
|---|---|---:|---:|---:|---:|---:|---:|
| 79 | M1 | (0, 4000) | 518 | 518 | 60 | 259 | 199 |
| 80 | M1 | (3800, 6200) | 409 | 282 | 22 | 144 | 116 |
| 83 | M1 | (0, 4000) | 139 | 139 | 1 | 134 | 4 |
| 84 | M1 | (3800, 7600) | 155 | 153 | 15 | 131 | 7 |
| 85 | M1 | (8700, 10000) | 390 | 121 | 5 | 80 | 36 |
| 86 | M4 | (0, 4000) | 697 | 697 | 98 | 358 | 241 |
| 87 | M4 | (3800, 8000) | 738 | 738 | 142 | 364 | 232 |
| 89 | M4 | (0, 4000) | 620 | 620 | 61 | 386 | 173 |
| 90 | M4 | (3800, 8000) | 585 | 585 | 97 | 270 | 218 |
| 合计 | | | 4,251 | 3,853 | 501 | 2,126 | 1,226 |

用 `others/exclude_area.xls` 中 `AREALABEL == V4` 的行，通过 `SesIdx` 匹配 MAT 文件，再逐个保留满足 `y1 < pos < y2` 的单元。79、80 等编号是录制 session 索引。这里的 `pos` 是探针上的记录位置。MAT 没有提供跨 session 追踪同一细胞的标识，因此本数据按 session 分别给单元编号。保留三类 `UnitType`，方便之后单独分析单单元。3,853 个单元中，`reliability_basic > 0.4` 有 3,468 个，`reliability_best > 0.4` 有 3,559 个。导出使用解剖条件筛选，可靠性作为元数据保留。[官方逐区域编码代码](https://github.com/liyipeng-moon/Triple-N/blob/main/Script/code/analysis_S5_encode_session.m)

## 图片与响应如何对齐

1. 原始 `response_basic` 和 `response_best` 的形状为 `[session 内单元, 1072 张刺激]`。例如 `ses79` 为 `[518, 1072]`。
2. 官方预处理按图片编号聚合同一 session 的有效呈现。MATLAB 第 `i` 列对应 `img_pool{i}`。逐像素比较确认 `0001.bmp` 到 `1000.bmp` 均与对应的 `img_pool` 匹配，大小均为 `227 × 227` RGB。1,000 张中没有像素完全相同的图像。用于定位的 72 张图从导出中排除。[官方预处理代码](https://github.com/liyipeng-moon/Triple-N/blob/main/Preprocess/Util/PostProcess_function.m)
3. 导出矩阵转为 `[图片, V4 单元] = [1000, 3853]`，使用 `float32`。Python 第 0 行对应 `0001.bmp`，第 999 行对应 `1000.bmp`。列按 session 顺序和原 MAT 内行号排列。比如 `M1_ses79_row0001` 指 M1、session 79 的 MATLAB 第 1 行。`units.csv` 同时提供 Python 的 0-based 导出列索引和 MATLAB 的 1-based 原始行号。
4. 两个响应矩阵各包含 3,853,000 个有限值，缺失数均为 0。`response_basic` 中有 425,069 个真实的零，范围为 0–248.85 Hz。`response_best` 中有 575,387 个真实的零，范围为 0–331.96 Hz。两个 bool mask 均随包保存，非有限输入会以 NaN 导出，mask 记为 `False`。

## 重复试次、响应窗口和噪声上限

- **实验有重复呈现。** 官方代码将有效呈现按图片 ID 分组并平均。每个 V4 session 都有单元的 `reliability_best` 为有限值。按官方算法，任何一张图少于两次有效呈现都会使该图的拆半均值缺一半，继而令全图相关失效。据此可以间接判断这 9 个 session 的每张自然图至少有两次有效呈现。当前 `Processed` 文件只有汇总值，确切次数、呈现顺序、逐试次放电和试次间变异需从逐试次数据核实。[官方文件结构](https://liyipeng-moon.github.io/Triple-N-Docs/Raw/) · [官方预处理代码](https://github.com/liyipeng-moon/Triple-N/blob/main/Preprocess/Util/PostProcess_function.m) · [官方可靠性计算](https://github.com/liyipeng-moon/Triple-N/blob/main/Script/utils/give_me_nc.m)
- **默认目标是 `response_basic`。** 官方生成脚本设置固定窗口 `70:220` ms，并对图像平均 PSTH 作时间平均，值是平滑后的放电率（Hz）。`response_best` 用按单元搜索的时间窗，`best_r_time1/2` 保存窗口。搜索涉及官方划分中的自然图，和未来项目划分可能重叠，因此主模型默认使用固定窗口。现有目标可用于 MSE。若后续拟合 spike count 的 Poisson 模型，需要逐试次计数。[官方 Processed 生成脚本](https://github.com/liyipeng-moon/Triple-N/blob/main/Script/code/analysis_S1_NSD_NC.m)
- **保留官方可靠性供参考。** `reliability_basic` 是官方固定窗的 Spearman–Brown 校正拆半可靠性，`reliability_best` 是最佳窗的可靠性。要针对本项目的 held-out 图像重新估计 noise ceiling，需获取对应 session 的 `Raw/GoodUnit`，或 H5 raster 与同 session 的伴随元数据。`meta_data.trial_valid_idx` 中去掉 0 后对齐 raster 的试次轴，再保留 ID 1–1000。`KSidx` 也可在 GoodUnit 文件中核对。[官方文件结构](https://liyipeng-moon.github.io/Triple-N-Docs/Raw/) · [官方可靠性计算](https://github.com/liyipeng-moon/Triple-N/blob/main/Script/utils/give_me_nc.m)

## 在 PyTorch 中读取

从仓库根目录运行。只读响应时可直接 `torch.load(..., weights_only=True, mmap=True)`。图像随样本打开，默认返回 `[3, 227, 227]` 的 RGB `uint8` 张量。可以传入 `transform`，它接收完整的 PIL RGB 图像。默认图片根目录随数据记录，移动 BMP 后可用 `image_root` 指定新路径。

默认矩阵形状为 `[1000, 501]`，M1 有 103 列，M4 有 398 列。`dataset.unit_ids[j]` 和 `dataset.unit_metadata` 中的 `monkey[j]`、`session_id[j]`、`mat_row_1based[j]` 均对应响应第 `j` 列。`all_units_column_index_0based[j]` 可用于查询全量包和 `units.csv` 中的对应列。

```python
from torch.utils.data import DataLoader
from My_own_digital_twin.triple_n_dataset import TripleNV4Dataset

dataset = TripleNV4Dataset(image_ids=[1, 578, 1000])
batch = next(iter(DataLoader(dataset, batch_size=3)))
print(batch["image"].shape)           # [3, 3, 227, 227]
print(batch["response"].shape)        # [3, 501]
print(batch["response_valid"].shape)  # [3, 501]
```

训练时将全局图片 ID 一次性划成互斥的 train、validation、test，再分别传入 `image_ids`。同一图片的所有 session 响应都在同一个矩阵行。若将来引入逐试次数据，也按同一组图片 ID 分配试次。

| 文件 | 内容 |
|---|---|
| [responses_single_units.pt](triple_n_v4/responses_single_units.pt) | 默认训练包，包含 501 个 single units 的响应、mask、图片索引和逐列元数据 |
| [responses.pt](triple_n_v4/responses.pt) | 全部 3,853 个 V4 单元的原始导出，可用于数据盘点 |
| [images.csv](triple_n_v4/images.csv) | BMP 文件名与响应矩阵行的映射 |
| [units.csv](triple_n_v4/units.csv) | 导出列、来源 MAT、原始单元行号与质量字段 |
| [sessions.csv](triple_n_v4/sessions.csv) | 全部 90 个 session 的核对表 |
| [summary.json](triple_n_v4/summary.json) | 机器可读的数据盘点 |

在 `dualneuron` Conda 环境中重新导出，需安装 `xlrd` 以读旧版 XLS。导出的数据只依赖 PyTorch、NumPy 和 Pillow 即可读取。

```powershell
conda activate dualneuron
python -m pip install xlrd
python My_own_digital_twin/prepare_triple_n.py
```

## 冻结 ResNet-50 特征缓存

[resnet50_layer3_0.npy](feature_map/resnet50_layer3_0.npy) 保存 `0001.bmp` 至 `1000.bmp` 的 `model.layer3[0]` 原始输出。矩阵形状为 `[1000, 1024, 15, 15]`，数据类型为 `float32`，轴顺序为图片、通道、高度、宽度。[manifest.json](feature_map/manifest.json) 记录逐行图片 ID、输入尺寸、权重校验值和提取设置。

提取脚本从本项目的 `StimuliNNN` 读取原尺寸 `227 × 227` RGB 图像。像素转换到 `[0, 1]` 后，由 `robustness.AttackerModel` 执行 ImageNet 标准化。ResNet 使用冻结的 `resnet50_l2_eps0.1.ckpt` 权重并处于评估模式。额外的 BatchNorm + ReLU 可在训练 readout 时接在缓存特征之后。

```python
import numpy as np

maps = np.load("My_own_digital_twin/feature_map/resnet50_layer3_0.npy", mmap_mode="r")
one_image = maps[577]  # 0578.bmp, shape [1024, 15, 15]
```

从仓库根目录在 `aiTry` 中提取。默认批量大小为 4，CPU 计算线程为 2。重跑时可以通过 `--output-dir` 指定一个新目录。

```powershell
conda activate aiTry
python My_own_digital_twin/extract_resnet_features.py
```

## 五折 Gaussian readout 试验

默认选取 single-unit 包的前五列，使用固定窗响应 `response_basic`。在仓库根目录执行：

```powershell
conda activate aiTry
python -m My_own_digital_twin.train_readout
python -m My_own_digital_twin.evaluate_readout
python -m My_own_digital_twin.plot_readout_rf
```

默认产物位于 `My_own_digital_twin/readout_cv`。重复执行训练命令可从最近一个完整轮次恢复，已完成的折与种子会跳过。可用 `--fold` 和 `--seed` 单独执行训练。缩短轮次的试跑应通过 `--output` 指定独立目录。

- `splits.json` 记录每折的 700 张训练图、100 张验证图与 200 张测试图。每个 `fold*_seed*.pt` 保存各阶段的最佳参数、归一化统计量、可恢复状态和逐轮损失与 RF 历史。
- `oof_predictions.npz` 按原始图片 ID 保存实测响应、逐种子预测和三种子平均预测。`oof_metrics.csv` 同时给出整体 OOF 指标与折间均值、样本标准差。`fold_metrics.csv` 记录每折结果。
- `checkpoint_selection.csv` 记录选用于预测与 RF 评估的 checkpoint。`rf_stage2.npz` 和三张 RF 图仅汇总 Stage 2 至少更新了一个 epoch 的运行。图上的坐标对应特征图位置，y 向下递增。

### Readout 消融比较

两种策略使用与基线相同的图片划分、种子、两段学习率与验证准则。GAP 保留 BatchNorm → ReLU，再对两个空间轴取均值。去除 BatchNorm 的版本对缓存特征直接做 ReLU，并保留 Gaussian pooling 和两阶段 RF 优化。

```powershell
python -m My_own_digital_twin.train_readout --strategy gap
python -m My_own_digital_twin.evaluate_readout --strategy gap
python -m My_own_digital_twin.train_readout --strategy no_batchnorm
python -m My_own_digital_twin.evaluate_readout --strategy no_batchnorm
python -m My_own_digital_twin.compare_readouts
```

训练和评估结果分别位于 `readout_cv_gap` 和 `readout_cv_no_batchnorm`。三种策略的 OOF 指标、逐折配对差和散点图位于 `readout_comparison`。指标差定义为当前策略减基线，MSE 的负差表示误差下降。散点图同一神经元的三个面板共用坐标范围。

### L1、响应分层和 PCA 对照

两组采用同一套五折响应分层和种子 42，训练共享 BatchNorm → ReLU → Gaussian RF pooling → 线性 readout。L1 惩罚为 `1e-3 × 五个单元线性权重绝对值之和的平均值`。每个单元各自划 50 个响应排序组，再联合分配图片，训练、验证、测试分别为 700、100、200 张。

PCA 对照将各空间位置视为样本，每折仅用 700 张训练图片拟合通道均值和协方差，保留前 500 个主成分。投影沿通道轴进行，空间网格保持 `15 × 15`，PCA 无白化。解释方差仅反映训练特征的方差，预测效果用留出图像评价。

```powershell
conda activate aiTry
python -m My_own_digital_twin.run_pca_readout
python -m My_own_digital_twin.plot_pca_readout
```

输出位于 `readout_pca_l1`。每折保存 PCA 基、投影缓存和两组 checkpoint。`response_balance.csv` 记录每个单元在各子集的响应分布，`pca_variance.csv` 记录训练集累计解释方差。`oof_metrics.csv` 及 `fold_metrics.csv` 记录逐单元指标，`oof_scatter.png` 展示配对散点图。更改 `--components` 时使用新的 `--output` 目录。

### Gaussian RF 采样对照

三组使用 1,024 通道的冻结特征、种子 42、同一套 20 个响应分位组的联合分层及固定窗 `response_basic`。三组均从第一轮联合训练。目标是标准化响应的 MSE，加上线性权重的 L1，系数为 `1e-3`。实际 batch size 为 64，使用 Adam，初始学习率 `3e-4`。验证 MSE 五轮未改善时学习率乘 `0.3`，累计四次后停止。最终 checkpoint 按验证 MSE 选择。

第一组使用共享 BatchNorm → ReLU → 确定性 Gaussian 池化。第二组使用 ReLU → 确定性 Gaussian 池化。第三组训练时从每图每单元的各向同性 Gaussian 采样，通过双线性插值取特征。中心坐标及采样点限制在 `[-1, 1]`。学习的 `sigma` 从 `0.8` 开始，其上限在 epoch 1–20 按几何序列降至 `0.15`，下限为 `0.02`。验证和测试使用固定中心。

```powershell
conda activate aiTry
python -m My_own_digital_twin.run_sampled_rf
python -m My_own_digital_twin.plot_sampled_rf
```

结果、逐折 checkpoint 和 RNG 恢复状态均位于 `readout_sampled_rf`。该目录包含三组配对 OOF 散点图和指标，以及采样组逐轮的中心和 `sigma`。

### 无 BatchNorm 的 PCA 维数对照

复用 `readout_sampled_rf` 中无 BatchNorm、确定性 Gaussian pooling 模型的五折划分和全通道 OOF 预测。新模型沿用种子 42、batch size 64、标准化响应 MSE 与线性权重 L1，以及相同的联合训练和按验证 MSE 调整学习率的规则。

每折仅用 700 张训练图拟合中心化、无白化的 PCA。用这组主成分将 1,000 张图片投影到 512 个通道，保留 `15 × 15` 空间网格。208 和 384 维模型读取同一缓存的前缀，所有模型在通道投影后应用 ReLU。

```powershell
conda activate aiTry
python -m My_own_digital_twin.run_pca_no_batchnorm
```

结果保存在 `readout_pca_no_batchnorm`，包括逐折 PCA 基及投影缓存、三个维数的 checkpoint、方差保留率、配对 OOF 指标和散点图。再次运行可从已保存的轮次继续。

### Full 与 PCA-384 的 L1 强度扫描

使用同一套种子 42、响应分层五折和无 BatchNorm 确定性 Gaussian pooling。L1 系数从 `0.0001`、`0.0003`、`0.001`、`0.003`、`0.01` 中取值，复用 `0.001` 的十个历史 checkpoint 和已有的逐折 PCA。训练协议和验证选择规则沿用原模型。

```powershell
python -m My_own_digital_twin.run_l1_sweep
python -m My_own_digital_twin.analyze_l1_sweep
```

结果保存在 `readout_l1_sweep`。Calibration slope 是在 OOF 样本上将实测放电率对预测放电率做带截距回归的斜率。报告同时给出预测与实测标准差之比。非零权重使用 `abs(w) > epsilon` 判断，主阈值为 `0.001`。

跨折稳定性在原始 1,024 通道中比较。对同一组 1,000 张图计算模型在各原始特征通道上的平均局部梯度，包含 PCA、ReLU 和 Gaussian 池化，并在 10 个折对上计算带符号余弦相似度和绝对梯度最大的 100 个通道的 Jaccard 重合度。公共图集在此用于诊断，训练和模型选择只使用各折训练图与验证图。Full 还另存原始线性系数的跨折余弦相似度。
