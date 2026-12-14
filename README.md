# Lumina-IMTVec · Subpixel-Vec (v3.2.0)

**Lumina-IMTVec v3.2.0**（下级工程：`Lumina-Subpixel-Vec`）是面向动漫插画、平涂立绘与 **Lumina Layer Studio（3D 多色浮雕/透光片）** 深度适配的**亚像素共享边界平面矢量化引擎**。

v3.2.0 基于 **V5 双阶段线条骨架神经网络 (`line_boundary_v5.onnx` + `line_refiner_v5_stage2.onnx`) + 轻量级自适应元参数 ONNX 预测器 (`meta_param_predictor.onnx`, `1.37 KB`) + Real-CUGAN 包浆修复预处理**，引入**双轨更新体系（增量热更新 WebUI 内一键下载并自动安装重启 / 全量大版本手动覆盖安装）**，修复了全格式透明通道（含 `RGB+tRNS` / `L+tRNS` / `PA` / `GIF`）与棋盘格显示，并全面采用 **Apple HIG macOS 创意工作室 WebUI**，默认输出**纯平涂渐变分阶、顶层零 `<g>` 扁平共享边界 SVG**，兼顾浏览器无缝显示与 Lumina Studio 原生极速转换。

---

## 核心特性

- **V5 双阶段线条骨架保护 + S-CIELAB 亚像素共享边界拓扑**
  - 一阶 V5 网络精准区分真线条与渐变过渡，将发丝、轮廓、彩色描边列为“一等公民”；二阶几何细化器清理低置信云雾并补强弱线条；
  - CIE 线性趾部 OKLab 感知合并 + 逆 PSF 去溢色填色 + 等宽描边规整与两趟暗晕/外缘毛刺净化，解决霓虹/彩带描边断裂、串色与杂点问题；
  - 共享链级 `L`（直线）/ `A`（圆弧）/ `Q`（二次贝塞尔）/ `C`（三次贝塞尔）多图元拟合与解析精确反转，实现零重叠、零空路径拓扑拼合。
- **尺度与画质自适应元参数推理（Scheme 1 + Scheme 2 ONNX）**
  - 自动提取 16 维物理特征（实测笔画宽、包浆评分、暗晕占比、色熵等），并通过 `1.37 KB` 岭回归残差 ONNX 模型（`< 0.001 ms/图`）自动调节 10 维连续阈值，无需针对单图手工调参。
- **四档单区纯平涂渐变分阶控制（低 / 中 / 高 / 极致）**
  - **低 (`low`)**：单块渐变区域最多 **≤ 3 阶**（赛璐璐硬分层 / 3D 打印精简友好）；
  - **中 (`medium`)**：单块渐变区域最多 **≤ 5 阶**（均衡柔和动漫分层）；
  - **高 (`high`，默认)**：单块渐变区域最多 **≤ 8 阶**（细腻腮红、肌肤与发丝）；
  - **极致 (`ultra`)**：单块渐变区域最多 **≤ 14 阶**（域内平滑 1D 色彩 PCA 微阶色带，丝滑无噪斑）。
- **Lumina Layer Studio 原生转换适配 (`output_profile="lumina"`)**
  - 严格输出顶层扁平 `<path fill="#rrggbb" fill-rule="evenodd" stroke="none"/>`（零 `<g>`、零 `<defs>`、零 `<linearGradient>`/`<radialGradient>`、零退化零面积回路），直接命中 Lumina 原生 C++ `lumina-svg-core` 与 `_try_parse_strict_top_level_path_svg` 极速路径；
  - 默认双兼容补缝底层严格对齐 Lumina 字节级快剥模板（`qq3d-gap-filler`，`stroke-width="2"`），浏览零白缝且导入自动剥离；WebUI 同时支持一键下载 **「Lumina 零描边 SVG」**（零描边、体积减半）。
- **双轨架构：便携 x86-64 C++17 底层加速 + 100% 保留纯 Python 参考实现**
  - 内置零外部依赖、零 AVX 兼容风险的便携 `x86_64` C++17 加速库（`core/_subpixel_accel_cpp.dll`，仅依赖 Windows 系统 UCRT），覆盖扩散、AA 去混、F1 原子面生长、RAG 邻接、S-CIELAB Mumford-Shah 合并、平面拓扑图平滑与批量 `L/A/Q/C` 拟合 7 个稳定底层内核；全尺寸 `896×1344` 动漫海报耗时从 `~75s` 降至 **`~25.7s`**（与纯 Python 渲染一致性 `46.25 dB`）；
  - 所有算法模块完整保留纯 Python 参考代码，后续迭代可随时通过环境变量 `LUMINA_DISABLE_CPP=1` 或 `LIMTVEC_DISABLE_CPP=1` 一键切换纯 Python 模式进行调试与对比验证。
- **Apple HIG 现代 WebUI + 双轨自动更新 + CLI**
  - 支持拖拽 / `Ctrl+V` 粘贴上传、GPU 零重绘拉帘对比与真 400%+ 矢量无闪烁缩放、高对比透明棋盘格、共享拓扑线框视图、可配置「最小区块合并 (px²)」与 `自动 (0)/4/8/20` 快捷预设、可靠的历史记录管理；
  - 内置**全量大版本 / 增量热更新双轨更新器（`core/updater.py`）**：增量更新可在 WebUI 内直接一键下载（免重下 28.8 MB ONNX 模型）、SHA-256 校验、自动原地覆盖并无缝重启；涉及新模型或新依赖的全量大版本则自动提示前往 GitHub 下载完整包手动升级。

---

## 快速启动（Windows）

双击运行 `start_webui.bat`，脚本会优先复用本机已就绪的 Python 环境（不重复下载依赖），若为全新环境则自动初始化隔离 `.venv` 并启动浏览器打开 `http://127.0.0.1:8092`。

### 命令行调用（CLI）

```bash
python cli.py input.png -o output.svg --tier high --gradient solid --profile lumina --gap-filler 0 --preprocess auto
```

| 参数 | 可选值 | 默认值 | 说明 |
| :--- | :--- | :---: | :--- |
| `--tier` | `low` / `medium` / `high` / `ultra` | `high` | 单区纯平涂渐变最多分阶档位（≤3 / ≤5 / ≤8 / ≤14 阶） |
| `--gradient` | `solid` / `svg_gradient` | `solid` | 默认纯平涂渐变（Lumina 原生适配）；可选真 SVG 矢量渐变 |
| `--profile` | `auto` / `lumina` / `standard` | `auto` | `solid` 自动启用 `lumina` 顶层零 `<g>` 原生结构 |
| `--auto-params` | `model` / `heuristic` / `off` | `model` | 自适应元参数模式（ONNX 预测器 / 物理规则 / 固定基线） |
| `--gap-filler` | 浮点数（如 `1.0` / `0.0`） | `1.0` | `>0` 输出 Lumina 快剥防缝底层；`0.0` 为纯零描边 3D SVG |
| `--preprocess` | `auto` / `light` / `heavy` / `off` | `auto` | Real-CUGAN 超分去噪预处理模式 |

---

## 许可证

沿用 `Lumina-IMTVec` 双重许可协议（详见 `LICENSE`、`LICENSE-APACHE-2.0`、`COMMERCIAL-LICENSE.md`、`THIRD_PARTY_LICENSES.md`）。
