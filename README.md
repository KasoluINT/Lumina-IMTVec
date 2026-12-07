# Lumina-IMTVec v2.1.0

> **25-Channel Structured Neural Field & Zero-Overlap Planar Half-Edge Dual-Layer Cubic Bézier SVG Engine**  
> 面向多色叠层 3D 打印（`Lumina-Layers`）与高精度插画矢量化的新一代纯 ONNX 双层平面矢量引擎。

[![License](https://img.shields.io/badge/Code-Apache--2.0-blue.svg)](LICENSE-APACHE-2.0)
[![Weights](https://img.shields.io/badge/Weights%20%26%20Assets-Non--Commercial%20Reference%20Only-red.svg)](COMMERCIAL-LICENSE.md)
[![Runtime](https://img.shields.io/badge/Runtime-Pure%20ONNX%20(Zero%20PyTorch)-green.svg)](THIRD_PARTY_LICENSES.md)

> **开源协议与商用声明**：本项目源代码采用 **Apache License 2.0** 开源；**自研训练的 5 个 ONNX 模型权重、合成语料与视觉样例严格禁止任何形式的商用与商用参考**（`CC BY-NC-SA 4.0`），详见 [LICENSE](LICENSE) 与 [COMMERCIAL-LICENSE.md](COMMERCIAL-LICENSE.md)。

---


## v2.1.0 更新亮点

- **26 通道 `BoundaryContourNetV4`（新增 `ch 25: highlight` 高光通道）+ 重训 Stage 2 Refiner**：
  - 逐笔画独立中轴 + 严格 Z 序可见性暗底复杂语料强化训练，完整保留黑底黑边与多色彩带中间分隔线。
  - 墨线提取自动执行 `墨线 - 高光` 差集，色块取色自动执行 `色块取色 - 高光` 扁平化取色，消除反光泛白。
- **拓扑包裹优先同化 & 圆弧转角保面积平滑**：
  - 4 邻域被包裹小色块优先由父色块同化，避免打破包裹产生阶梯边界。
  - 共享半边平滑器新增 `max_perp <= 2.2 px` 门控与保面积 Taubin 圆弧平滑，彻底杜绝小色块被弦切越界。
- **Web Studio 前端交互升级**：
  - 新增**墨线最小宽度**（默认 `1.4 px`）、**墨线最大宽度**（默认 `3.3 px`）、**锯齿平滑跨度**（默认 `10.0 px`）实时可调。
  - 全部数值型参数支持**直接点击数字行内编辑输入**（`Enter` 确认 / `Esc` 取消），与滑块双向联动。

## 一、五阶段全流程效果图（Pipeline Stages）

![5-Stage Pipeline](docs/showcase/pipeline_stages.jpg)

从左至右依次为：
1. **输入插画原图**（复杂动漫高密度花朵、发丝、彩虹结绳）
2. **26 通道 `BoundaryContourNetV4` 神经结构场**（边界概率 + 8 方向脊响应 + 曲率 $|\kappa|$ + `C0`/`G1`/`Junction` 节点 + 独立 4 通道 `head_ink`）
3. **Layer-1 零重叠平面分色层**（共享半边拓扑，相邻色块重叠面积严格为 `0.0 px²`）
4. **Layer-2 连续三次贝塞尔墨线层**（`2×` sRGB 校准、细发丝防断线、抗背景色渗）
5. **最终双层无缝 SVG 渲染成品**

---

## 二、主要创新内容与核心改进（对比 v1.1.x）

1. **统一 26 通道结构化神经场（`BoundaryContourNetV4` + Stage-2 细线精修）**
   - 用 `boundary_contour_v4.onnx`（3.31 MB）+ `heatmap_refiner_stage2.onnx`（4.30 MB）+ 3 个轻量渐变掩码模型（总计 **5 个自包含单文件 ONNX，14.8 MB**，较 v1.1.x 的 8 模型 37.7 MB 体积缩减 **61%**），零 PyTorch 依赖。
2. **严格零重叠共享半边平面拓扑编译（Shared Half-Edge Planar Graph）**
   - 所有相邻色块的公共边只拟合一次三次贝塞尔，正向/反向复用，彻底消除相邻色块间的重叠（`color_overlap_area_px2 == 0.0`）与抗锯齿白缝，直接通过 `lumina_svg_core` 3MF 多色切片校验。
3. **法向色谷正交投影去碎条（Orthogonal-Projection Color Valley）**
   - 将双侧色差改为像素在两侧颜色线性过渡段 $[\mathbf{c}_+, \mathbf{c}_-]$ 上的正交残差距离，消除抗锯齿台阶边缘误触发的彩色 `layer="ink"` 碎条（单图多余子路径下降高达 **82%**）。
4. **50% sRGB 抗锯齿边界校准与细发丝共线断口桥接**
   - 修正深色墨线外圈 `L <= 0.36` 截断引起的约 `0.5 px` 缩窄问题（圆环 PSNR 提升 **`+2.88 dB`**，中位误差 `0.43 → 0.27 px`）；引入双侧暗谷追踪、共线端点断口桥接与线性光射线解混，根治亚像素发丝跨高光带时的周期性断线与异色污染。
5. **零越界三角溢出保护 & 深底反白细线提取**
   - 在尖角外推中引入 `raw_ink` 隔离墙与整锥色差否决，彻底消除彩虹条纹中的直线型越界三角色块；在深底场景锁死空暗画布并对称提取亮脊反白细线。
6. **C++ 加速器 + 100% 纯 Python 回退 & 安全合规加固**
   - 显式调用 `onnxruntime.disable_telemetry_events()` 关闭 Windows 遥测；移除 `nvidia-smi` 与外部调试写文件口子；升级 `Pillow >= 13.0.0`（修复 `GHSA-wqgw-9xfh-qf2g`）。

---

## 三、核心计算公式摘要（详见 [ARCHITECTURE_SPEC.md](ARCHITECTURE_SPEC.md)）

- **26 通道亚像素偏移与法向量解码**：
  $$\Delta x = (c_4 - 0.5) \cdot 24.0,\quad \Delta y = (c_5 - 0.5) \cdot 24.0,\quad \theta = \frac{1}{2}\mathrm{atan2}(2c_7 - 1,\; 2c_6 - 1)$$
- **法向色谷正交投影残差**（单侧抗锯齿台阶 $\approx 0$，真彩色细线保留完整色差）：
  $$t^* = \mathrm{clip}\!\left(\frac{\langle \mathbf{w}\odot(\mathbf{c}-\mathbf{c}_+),\; \mathbf{w}\odot(\mathbf{c}_--\mathbf{c}_+) \rangle}{\max(\|\mathbf{w}\odot(\mathbf{c}_--\mathbf{c}_+)\|_2^2, 10^{-6})},\; 0,\; 1\right),\quad V_{\text{color}} = d_{\text{OKLab},w=2}\!\left(\mathbf{c},\; \mathbf{c}_+ + t^*(\mathbf{c}_--\mathbf{c}_+)\right)$$
- **线性光墨色射线解混**（剥离浅紫/暖肤背景对细黑线的色度渗透）：
  $$\alpha_{\text{ray}} = \frac{\langle \mathbf{T}_{\text{lin}} - \mathbf{B}_{\text{lin}}, \mathbf{A}_{\text{lin}} - \mathbf{B}_{\text{lin}} \rangle}{\|\mathbf{A}_{\text{lin}} - \mathbf{B}_{\text{lin}}\|_2^2},\quad \hat{\mathbf{T}}_{\text{lin}} = \mathrm{clip}\!\left(\mathbf{B}_{\text{lin}} + \mathrm{clip}(\alpha_{\text{ray}}, 0, 1)(\mathbf{A}_{\text{lin}} - \mathbf{B}_{\text{lin}}),\; 0,\; 1\right)$$

---

## 四、量化评测与效果展示

### 1. 复杂动漫插画全图与局部 2× 对比（`A6.png`，`1248×1889`）
- **实测指标**：`3.83 MB`、`837` 路径（其中墨线 `58` 条）、`lumina_svg_core` 校验 `status=supported`（`visible=1664, holes=3298`）。

| 全图对比（左：原图 / 右：SVG 渲染） |
| :---: |
| ![A6 Full Comparison](docs/showcase/a6_full_comparison.jpg) |

| 帽檐与刘海细发丝防断线防异色（2×） | 彩虹结绳零越界三角溢出（2×） |
| :---: | :---: |
| ![A6 Bangs Detail](docs/showcase/a6_detail_bangs.jpg) | ![A6 Stripes Detail](docs/showcase/a6_detail_stripes.jpg) |

### 2. 合成精确真值 SVG 路径相似度评测
在未见种子的 ONNX 合成语料（6 组）与高密度强漩涡多色压力测试（3 组，40–60 叠层路径）上，剔除被遮挡的不可见路径后评测：

| 测试集 | 平均 PSNR | 双向 Chamfer | 中位误差 | P95 误差 | F1@1px | F1@2px | 切线一致性 `\|cos θ\|` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ONNX 合成语料 6 组均值** | **33.85 dB** | **0.618 px** | **0.243 px** | **0.979 px** | **95.25%** | **98.12%** | **0.9854** |
| **高密度强漩涡多色 3 组均值** | **24.09 dB** | **0.595 px** | **0.253 px** | **2.416 px** | **88.16%** | **94.16%** | **0.9609** |

![Synthetic Path Eval](docs/showcase/synth_path_eval.jpg)
![Complex Swirl Wireframe](docs/showcase/complex_swirl_wireframe.jpg)

### 3. 矢量产物样例
- 可直接查看双层三次贝塞尔 SVG 样例：[docs/samples/sample_complex_swirl.svg](docs/samples/sample_complex_swirl.svg)

---

## 五、快速使用（Release 开箱即用）

1. 在 [Releases](https://github.com/KasoluINT/Lumina-IMTVec/releases) 下载 `Lumina-IMTVec-v2.1.0-windows.zip` 并解压（已内置全部 5 个自包含 ONNX 权重与 C++ 加速模块）。
2. 安装 Python 3.12+ 依赖（推荐独立虚拟环境）：
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\pip install -r requirements.txt
   ```
3. 双击 `start_webui.bat` 启动本地 Web Studio（`http://127.0.0.1:8092`），拖入插画即可一键导出双层平面 SVG。
