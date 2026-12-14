# Lumina-IMTVec · Subpixel-Vec (v3.3.0)

**Lumina-IMTVec v3.3.0**（下级工程：`Lumina-Subpixel-Vec`）是面向动漫插画、平涂立绘与 **Lumina Layer Studio（3D 多色浮雕/透光片）** 深度适配的**亚像素共享边界平面矢量化引擎**，现已全面支持 **Windows 与 macOS（Apple Silicon M 系列 + Intel）免环境绿色便携整合包**，且所有版本共用轻量级 WebUI 一键增量热更新。

v3.3.0 采用 **0 MB「V5 先行结构化重建」（无振铃 2× + 亮度引导 4:2:0 色度对齐 + V5 屏障测地线域变换 + 2D 净锚冲击锐化）+ 核心/脊心加权逆 PSF 填色 + S-CIELAB & CIEDE2000 JND 感知并色**，内置 **0 MB 零权重自动抠图去底与等距自定义有色厚边** 及**独立后置更新进程双轨热更新体系**，提供 **Apple HIG macOS 创意工作室 WebUI**，默认输出**纯平涂渐变分阶、顶层零 `<g>` 扁平共享边界 SVG**。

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
  - 内置零外部依赖、零 AVX 兼容风险的便携 `x86_64` C++17 加速库（`core/_subpixel_accel_cpp.dll`，仅依赖 Windows 系统 UCRT），覆盖测地线域变换、2D 净锚冲击锐化、扩散、AA 去混、F1 原子面生长、RAG 邻接、S-CIELAB Mumford-Shah 合并、平面拓扑图平滑与批量 `L/A/Q/C` 拟合 9 个稳定底层内核；
  - 所有算法模块完整保留纯 Python 参考代码，后续迭代可随时通过环境变量 `LUMINA_DISABLE_CPP=1` 或 `LIMTVEC_DISABLE_CPP=1` 一键切换纯 Python 模式进行调试与对比验证。
- **Apple HIG 现代 WebUI + 双轨自动更新 + CLI**
  - 支持拖拽 / `Ctrl+V` 粘贴上传、GPU 零重绘拉帘对比与真 400%+ 矢量无闪烁缩放、高对比透明棋盘格、共享拓扑线框视图、可配置「最小区块合并 (px²)」与 `自动 (0)/4/8/20` 快捷预设、可靠的历史记录管理；
  - 内置**全量大版本 / 增量热更新双轨更新器（`core/updater.py`）**：增量更新可在 WebUI 内直接一键下载（免重下 28.8 MB ONNX 模型）、SHA-256 校验、自动原地覆盖并无缝重启；涉及新模型或新依赖的全量大版本则自动提示前往 GitHub 下载完整包手动升级。

---

## 快速启动（Windows & macOS）

### Windows
- **免环境绿色整合包（推荐，无 Python / 无加速也能秒开）**：下载 `Lumina-IMTVec-v3.3.0-windows-portable.zip`，解压后直接双击 `start_webui.bat`（自动使用内置 `runtime\python.exe`，零联网启动并打开 `http://127.0.0.1:8092`）。
- **轻量源码包（已有 Python 环境）**：下载 `Lumina-IMTVec-v3.3.0-windows.zip`，双击 `start_webui.bat`（默认优先清华 PyPI 源自动配置 `.venv`）。

### macOS（Apple Silicon M1–M4 / Intel）
- 下载对应架构的免环境便携包（Apple Silicon 选 `Lumina-IMTVec-v3.3.0-macos-arm64-portable.tar.gz`，Intel 选 `x86_64`），解压后双击 `start_webui.command`。
- **首次运行 Gatekeeper 提示**：因开源项目未经 Apple 付费签名公证，若系统提示“无法验证开发者”，在解压目录内打开终端执行一次 `xattr -cr .` 后再双击 `start_webui.command`（或运行 `./start_webui.sh`）即可永久放行。
- 便携版与轻量版在后续更新中**完全共用同一份 ~585 KB 增量包**，直接在 WebUI 顶部点击绿色「一键下载并安装」即可自动升级且保留内置 `runtime/` 与 `weights/`。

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
