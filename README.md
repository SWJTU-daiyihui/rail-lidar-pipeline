# rail-lidar-pipeline

面向大规模铁路走廊移动激光扫描（MLS / LiDAR）三维点云的**零外部编译依赖稀疏三维语义分割、无原子冲突静态图部署（TorchScript / ONNX）与钢轨/接触网三维矢量化（GeoJSON / AutoCAD DXF）**开源工程管线。

![Real Corridor Segmentation and 3D Vectorization](assets/corridor_segmentation_and_3d_vectors.png)

---

## 一、设计目标与核心工程特性

1. **零 C++/CUDA 扩展编译依赖的原生稀疏三维卷积（`rail_lidar.sparse`）**
   - 基于无碰撞 64 位坐标哈希（自适应负坐标平移防越界）、13 半空间对称二分邻域查表与 `2×2×2` 八分体上下采样表，通过自定义前向/反向 `torch.autograd.Function` 实现 4 级编码-解码 `SparseResUNet3D`。
   - 无需编译 `spconv` 或 `MinkowskiEngine`，在 Windows、Linux 与云端 GPU（Colab T4 / L4 / A100）上纯 PyTorch 开箱即跑；有效体素输出与稠密 `F.conv3d` 达 `1e-12` 双精度逐位一致，并通过 `torch.autograd.gradcheck` 数值梯度核验。

2. **无 `ScatterAdd` 原子写冲突的 TorchScript / ONNX 部署图转换（`rail_lidar.deploy`）**
   - 针对常规稀疏三维卷积因动态查表与非确定性 `ScatterAdd` 难以导出推理引擎的问题，将五级稀疏拓扑前置为带零哨兵边界行的稠密邻域索引矩阵 `(N_l, 27)`，并将八分体上采样化简为单次 `(M, C_in) × (C_in, 8·C_out)` 矩阵乘加一维扁平索引 `Gather`。
   - 整张导出计算图仅包含标准确定性算子（`Pad + Gather + MatMul + BatchNormalization`），支持**任意动态体素数**的 `TorchScript`（`libtorch` C++ 直读）与 `ONNX Runtime / TensorRT` 部署，与原图输出最大绝对偏差 `< 1e-5`。

3. **双公开铁路基准集流式 I/O 与 `4.2×` 紧凑分片（`rail_lidar.data`）**
   - 自适应二进制/ASCII `.ply` 与 `.las/.laz` 分块流式读取，支持百万至千万点级长走廊恒定内存无标签 `5 cm` 体素化与 `100%` 原始点逆映射回投。
   - 提供 `compact_v1` 量化体素缓存格式（`5 cm` 体素下坐标量化误差 `< 0.25 mm`，存储与传输体积压缩 `4.2×`）。
   - 内置 **`WHU-Railway3D`（11 类，71/24/24 划分，已剔除上游列表中 `section004.ply` 训练/测试重叠泄漏）** 与 **`SemanticRail3D-V2`（12 类，含 Zenodo ZIP64 HTTP Range 按需流式拉取器）** 双公开基准支持。

4. **多股并行钢轨与架空接触网三维矢量化（`rail_lidar.geometry`）**
   - 在走廊主方向二维 PCA 坐标系下，通过各向异性三维 KD-Tree 半径图连通分量自动分离双线/多股并行钢轨及上下层接触线、承力索；经纵向分箱 MAD 离群剔除与自然三次样条拟合，自动计算**坡度补偿后的接触线/承力索相对轨面导高**。
   - 零第三方 CAD 库依赖，直接导出带三维高程与拟合残差属性的 **`GeoJSON` (`LineStringZ`)**（QGIS / CesiumJS 直读）与分图层赋色的 **AutoCAD R12 `DXF` (`3DPOLYLINE`)**（AutoCAD / CloudCompare 直读）。

---

## 二、管线架构

```mermaid
flowchart LR
    A["原始点云流 (.las / .laz / .ply)<br/>磁盘分块或字节流"] --> B["无标签 5 cm 均匀体素化<br/>保留 100% 原始点逆映射索引"]
    B --> C["原生 SparseResUNet3D<br/>或零原子冲突 TorchScript / ONNX 图"]
    C --> D["重叠滑窗 + 4 视角正交 TTA<br/>100% 原始点语义类别与置信度回投"]
    D --> E["各向异性三维图聚类分股<br/>MAD 抗噪三次样条拟合 & 坡度补偿导高"]
    E --> F["三维 GIS / CAD 交付产物<br/>GeoJSON (LineStringZ) + AutoCAD DXF"]
```

---

## 三、公开基准实测结果（Colab Tesla T4 GPU）

### 3.1 `SemanticRail3D-V2` 分割精度（20 训练走廊 / 6 隔离验证走廊，`3,013,088` 个 5 cm 体素）

训练配置：`base_channels=32`，`CE + 0.7 × Lovász-Softmax`，类别均衡稀有类走廊裁剪，Turing T4 `FP16` 混合精度训练 25 轮（实测记录见 [benchmarks/semanticrail_val_tta_metrics.json](benchmarks/semanticrail_val_tta_metrics.json) 与 [benchmarks/semanticrail_train_history.json](benchmarks/semanticrail_train_history.json)）：

| 类别 / 汇总指标 | 验证集体素支持度 | 体素占比 | IoU (`4×TTA`) | F1 | Recall |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Unclassified`（合并地面/道床/植被背景） | `2,855,035` | `94.75%` | `99.37%` | `99.68%` | `99.48%` |
| `Rail`（钢轨） | `69,520` | `2.31%` | **`90.54%`** | `95.03%` | `96.04%` |
| `Contact wire`（接触线） | `24,955` | `0.83%` | **`86.36%`** | `92.68%` | `99.59%` |
| `Masts`（接触网支柱） | `26,831` | `0.89%` | **`81.97%`** | `90.09%` | `96.19%` |
| `Droppers`（极细垂向吊弦） | `2,421` | **`0.08%`** | **`78.34%`** | `87.86%` | `93.68%` |
| `Catenary`（上层承力索） | `14,837` | `0.49%` | **`77.38%`** | `87.25%` | `93.22%` |
| `Marks`（轨道标识） | `1,335` | `0.04%` | **`90.95%`** | `95.26%` | `99.33%` |
| `Other wires`（其他附加线缆） | `18,154` | `0.60%` | `61.06%` | `75.82%` | `66.94%` |
| **8 有效出现类平均 `mIoU` (`gt_present`)** | **`3,013,088`** | `100%` | **`83.25%`** (单视角 `83.05%`) | — | **`93.06%`** |

> **评估口径说明**：`SemanticRail3D-V2` 将道床、路基与植被统一归入 `Unclassified`（占体素 `94.75%`），因此整体准确率 `OA = 99.14%` 主要受背景基数支配，评估模型能力应重点考察低占比细长前景构件（如仅占 `0.08%` 体素的吊弦 `Droppers` 与 `0.83%` 的接触线）的单类 IoU。此外，本抽样验证集包含 12 类中的 8 个区间常规出现类（车站罕见标志牌类 `support = 0` 不计入 `miou_gt_present` 分母）。

### 3.2 长走廊推理吞吐、显存与双线三维矢量化实测

- **`WHU-Railway3D` 农村段 `section002` 整景滑窗基准**（[benchmarks/whu_t4_corridor_benchmark.json](benchmarks/whu_t4_corridor_benchmark.json)）：
  走廊跨度 `88.35 m`，共 `616,772` 个 5 cm 体素；在 `Tesla T4` 上 `100%` 覆盖滑窗推理耗时 **`3.456 s`**，PyTorch 峰值显存仅 **`584.0 MB`**。
- **`SemanticRail3D-V2` 验证集双线走廊 `cloud247_Seg1.laz` 端到端矢量化**（导出样例见 [benchmarks/cloud247_Seg1_vectors.geojson](benchmarks/cloud247_Seg1_vectors.geojson) 与 [benchmarks/cloud247_Seg1_vectors.dxf](benchmarks/cloud247_Seg1_vectors.dxf)）：
  输入 `974,953` 原始点（`539,691` 个 5 cm 体素），全链路耗时 `7.91 s`（I/O `0.65 s` + 体素化 `0.54 s` + 推理 `5.58 s` + 三维矢量化 `1.13 s`），完整分离出双线 **4 根钢轨**（弧长 `38.77~38.82 m`，拟合残差 RMS `26.7~38.4 mm`）、**左右双线接触线**（实测平均导高 **`5.036 m` / `5.029 m`**）及**上层承力索**（实测平均导高 **`6.019 m`**）。

---

## 四、快速开始

### 1. 安装

```bash
pip install -e .
# 如需导出并运行 ONNX Runtime 推理：
pip install -e ".[export]"
```

### 2. 免数据集 5 秒一键体验（合成弯曲坡道双线走廊）

无需下载任何外部数据集或权重，直接验证体素化、网络前向、零原子冲突部署图数值对齐及 `GeoJSON` / `DXF` 矢量化：

```bash
python demo.py
```

### 3. 对真实 `.las / .laz / .ply` 点云执行分割与三维矢量化

```bash
rail-lidar infer \
  --input /path/to/corridor.laz \
  --checkpoint weights/best_semanticrail_sparse_resunet.pt \
  --out-geojson outputs/corridor_vectors.geojson \
  --out-dxf outputs/corridor_vectors.dxf \
  --out-summary outputs/summary.json
```

### 4. 运行全套单元测试（13 项：稠密卷积对齐、`gradcheck`、零泄漏审计、矢量化、TorchScript/ONNX）

```bash
python -m unittest discover -s tests -v
```

### 5. 云端 GPU 训练复现

- **`SemanticRail3D-V2`（直连 Zenodo 开放源或本地 `.laz` 目录）**：
  ```bash
  python scripts/train_semanticrail.py --work-dir /content/sr_work --out-dir /content/runs/sr_v1 --epochs 25 --tta-views 4
  ```
- **`WHU-Railway3D`（全量 71 训练 / 24 验证 5 cm 分片）**：
  可直接在 Google Colab 打开 [notebooks/colab_train_whu_full95.ipynb](notebooks/colab_train_whu_full95.ipynb) 挂载云盘分片一键运行，或使用命令行：
  ```bash
  python scripts/train_whu.py --cache-dir /path/to/whu_shards --out-dir runs/whu_v1 --epochs 40 --tta-views 4
  ```

---

## 五、目录结构

```text
rail-lidar-pipeline/
├── src/rail_lidar/
│   ├── sparse/          # 64 位无碰撞坐标哈希、13 半空间邻域表、八分体表与自定义 autograd 稀疏卷积
│   ├── models/          # 4 级编码-解码 SparseResUNet3D、幂次重加权 CE + Lovász-Softmax 与 ModelEMA
│   ├── data/            # 流式 .ply/.las/.laz 读取、无标签 5 cm 体素化、4.2x 紧凑分片及 WHU / SemanticRail3D 管线
│   ├── engine/          # 稀有类走廊采样训练引擎、自适应 FP16/BF16 混合精度与 100% 覆盖 4×TTA 滑窗评测
│   ├── geometry/        # 各向异性三维图聚类分股、MAD 抗噪三次样条拟合与零依赖 GeoJSON / AutoCAD DXF 导出
│   ├── infer/           # 原始点云 100% 语义回投与端到端三维矢量化推理管线
│   ├── deploy/          # 零 ScatterAdd 原子冲突的矩阵化 TorchScript / ONNX 动态体素导出器
│   └── cli.py           # `rail-lidar infer` 命令行工具
├── scripts/             # WHU / SemanticRail3D 训练入口与 300 DPI 三视图可视化脚本
├── notebooks/           # Google Colab 云端 GPU 全量训练笔记本
├── benchmarks/          # Colab Tesla T4 实测 JSON 指标与真实双线走廊 GeoJSON / DXF 导出样例
├── assets/              # 真实走廊三维分割与矢量化渲染成果图
├── tests/               # 13 项单元与端到端集成测试
└── demo.py              # 免数据集 5 秒一键演示脚本
```

## 六、开源许可

本项目采用 [MIT License](LICENSE) 开源。数据集版权归各自原始发布方所有（`WHU-Railway3D` 归武汉大学课题组，`SemanticRail3D-V2` 遵循 Zenodo CC-BY 协议）。
