<div align="center">

<img src="assets/icon.png" alt="Lumina-IMTVec Logo" width="88" height="88" />

# Lumina-IMTVec · Subpixel-Vec Studio

### 把任意动漫插画、压损 JPG 与海报，一键重构为 **0 重叠 · 无限放大 · 可编辑纯矢量 SVG**

**同时征服两大刚需场景：Lumina 3D 多色叠层打印（纯平涂分层） × 商业平面 / 贴纸设计（真 SVG 渐变 + 0 MB 自动抠图与模切厚边）**

<p>
  <a href="https://github.com/KasoluINT/Lumina-IMTVec/releases/latest">
    <img src="https://img.shields.io/github/v/release/KasoluINT/Lumina-IMTVec?label=Latest%20Release&color=0071ec&style=flat-square" alt="Latest Release" />
  </a>
  <img src="https://img.shields.io/badge/Platform-Windows%20%7C%20macOS%20(M1--M4%20%26%20Intel)-1c1c1e?style=flat-square" alt="Platform" />
  <img src="https://img.shields.io/badge/Engine-V5%20ONNX%20%2B%20C%2B%2B17%20(Zero%20PyTorch)-137532?style=flat-square" alt="Engine" />
  <img src="https://img.shields.io/badge/Modes-%E7%BA%AF%E5%B9%B3%E6%B6%82%E5%88%86%E5%B1%82%20%7C%20%E7%9C%9F%20SVG%20%E6%B8%90%E5%8F%98-7c3aed?style=flat-square" alt="Dual Modes" />
  <a href="LICENSE-APACHE-2.0">
    <img src="https://img.shields.io/badge/Code-Apache--2.0-2563eb?style=flat-square" alt="Apache-2.0" />
  </a>
  <a href="COMMERCIAL-LICENSE.md">
    <img src="https://img.shields.io/badge/Weights-Non--Commercial-dc2626?style=flat-square" alt="Weights Non-Commercial" />
  </a>
</p>

<p>
  <a href="#studio">实机界面</a> •
  <a href="#cases">6 大硬核案例</a> •
  <a href="#features">核心特性</a> •
  <a href="#install">一键下载（免环境）</a> •
  <a href="#architecture">技术架构与基准</a> •
  <a href="#cli">命令行 CLI</a> •
  <a href="CHANGELOG.md">更新日志</a>
</p>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/showcase/webui_studio_dark.jpg" />
  <source media="(prefers-color-scheme: light)" srcset="docs/showcase/webui_studio_light.jpg" />
  <img src="docs/showcase/webui_studio_light.jpg" alt="Lumina-IMTVec Subpixel-Vec Studio v3.3.1 实机预览" width="100%" />
</picture>

<sub>▲ <b>Lumina-IMTVec v3.3.1</b> Apple HIG 创意工作室实机界面（自动随系统切换浅/深色主题 · GPU 120fps 零重绘拉帘对比 · 真 400%+ 矢量放大）</sub>

</div>

---

## 为什么选择 Lumina-IMTVec？

传统位图转矢量工具在面对**二次元插画、高密度发丝、低画质网图 JPG、柔和光影渐变**时，常常出现**断线成珠串、色块互相堆叠、碎路径爆炸、暗晕杂色**，既无法导入 3D 多色打印切片，也无法在 Illustrator / Figma 中二次编辑。

**Lumina-IMTVec（`Subpixel-Vec v3.3`）** 采用自研 **V5 双阶段线条骨架神经网络 + 0 MB 物理级结构修复 + 共享半边零重叠平面拓扑引擎**，将发丝、轮廓与彩色描边作为“一等公民”保护，一键生成**既能直通 Lumina 3D 打印、又能进商业设计软件直接编辑**的干净纯矢量 SVG。

<table>
  <tr>
    <td width="33%" valign="top">
      <h4>🎨 双引擎输出模式</h4>
      <b>纯平涂分层</b>（默认）：顶层零 <code>&lt;g&gt;</code>、零重叠纯色路径，直通 <b>Lumina Layer Studio</b> 极速 3D 多色切片。<br/>
      <b>真 SVG 渐变</b>：原生 <code>&lt;linearGradient&gt;</code> + 焦点/椭圆 <code>&lt;radialGradient&gt;</code>，适配 AI / CorelDRAW / Figma。
    </td>
    <td width="33%" valign="top">
      <h4>🧵 V5 线条骨架 · 永不断线</h4>
      两阶段 V5 线条边界网络配合自判式串色清洗、共线抗珠串与 <code>≥2 subpx</code> 最小线宽缝合；四档切色不削弱细线，极细白发、霓虹彩带与双瞳高光 100% 完整保留。
    </td>
    <td width="33%" valign="top">
      <h4>✂️ 0 MB 自动抠图 &amp; 模切厚边</h4>
      复用 V5 边界作为防漏墙，<b>零额外模型体积</b>即可精准剥离纯色、渐变与假棋盘格背景（白底白衣不渗漏），并支持一键生成 <code>1–60 px</code> 任意纯色等距贴纸/挂件厚边。
    </td>
  </tr>
  <tr>
    <td width="33%" valign="top">
      <h4>🧹 0 MB V5 先行压损修复</h4>
      彻底淘汰 15.5 MB 黑盒超分模型，先锁骨架再做无振铃 2× + 4:2:0 色度对齐 + 测地线域变换 + 2D 净锚冲击锐化，模糊包浆 JPG 还原为刀锋般锐利的矢量曲线。
    </td>
    <td width="33%" valign="top">
      <h4>⚡ 便携 C++17 + GPU 双轨加速</h4>
      9 大底层算法内核编译为便携 <code>x86-64</code> / macOS <code>arm64 &amp; x86_64</code> 原生动态库（零 AVX 崩溃），单图最快 25 秒级出图；完整保留纯 Python 参考实现，随时可切回调试。
    </td>
    <td width="33%" valign="top">
      <h4>📦 零环境便携包 &amp; 一键热更新</h4>
      Windows / macOS（M1–M4 &amp; Intel）均提供内置 Python 3.12 的<b>免环境绿色整合包</b>，双击即用零联网；全平台共用 <b>~618 KB WebUI 一键增量热更新</b>，永不重下模型。
    </td>
  </tr>
</table>

---

<a id="studio"></a>

## 🖥️ 一、实机界面（Apple HIG 创意工作室）

全新重构的 **Subpixel-Vec Studio** 遵循 Apple HIG 设计规范（全文本与控件明/暗双模式对比度均通过 WCAG `≥ 4.5:1` 校验），支持系统主题自动跟随、可折叠检查器（`Ctrl+\` / `⌘\`）、拖拽与 `Ctrl+V` 粘贴上传、GPU 双层反向 `translate3d` 丝滑拉帘、实时拓扑线框与悬浮 Liquid Glass 质量指标弹层。

<table>
  <tr>
    <td width="50%" align="center">
      <img src="docs/showcase/webui_studio_light.jpg" alt="浅色主题 WebUI 实机截图" width="100%" /><br/>
      <sub><b>浅色主题（Light Mode）</b> · 默认选中「纯平涂分层」，一屏完整呈现 01–03 步进检查器与 <code>MOUSSE</code> 拉帘对比</sub>
    </td>
    <td width="50%" align="center">
      <img src="docs/showcase/webui_studio_dark.jpg" alt="深色主题 WebUI 实机截图" width="100%" /><br/>
      <sub><b>深色主题（Dark Mode）</b> · 深黑画布背景、悬浮 Liquid Glass 8 项拓扑指标弹层与 <code>A6</code> 实时对比</sub>
    </td>
  </tr>
</table>

> **效率快捷键**：`1` 拉帘对比 · `2` 纯矢量 · `3` 拓扑线框 · `4` 原图 · 按住 `Space` 速览原图 · `0` 适应窗口 · `+ / -` 缩放 · `Ctrl+\` / `⌘\` 折叠侧栏。

---

<a id="cases"></a>

## 🔥 二、6 大真实场景实测对比

> 以下所有效果图均为 **`Lumina-IMTVec v3.3.1`（C++17 + V5 ONNX）** 真机实跑导出 SVG 后，经 `resvg` 无损光栅化并与原图像素级对比生成（点击任意图片可查看大图细节）。

### 案例 1 · 高密度动漫插画纯平涂重构（Lumina 3D 打印原生模式）
<p align="center">
  <img src="docs/showcase/case1_flat_mousse.jpg" alt="案例 1：Melon Mousse 高密度插画纯平涂重构" width="100%" />
</p>

- **实测亮点**：整张高复杂度绿金海报仅用 **`72` 种纯色 / `2,831` 个零重叠平面区域** 即可还原全部细节（PSNR **`25.93 dB`**，耗时 **`28.63s`**）；放大看发丝流畅不断裂、鼻尖微点完好保留、底部文字 `MELON MOUSSE CAKE` 轮廓比原图更锐利干净。

---

### 案例 2 · 极细白发轮廓、微距双瞳与高饱和彩虹绳结（4× 无限放大）
<p align="center">
  <img src="docs/showcase/case2_hairline_a6.jpg" alt="案例 2：A6 极细白发与高密度彩虹绳结" width="100%" />
</p>

- **实测亮点**：面对极易断裂的浅灰/白发极细线条与超高密度彩虹水引绳结，V5 骨架与逆 PSF 纯色求解实现**零断线、零色块粘连、零串色**；微距放大后爱心渐变瞳孔与高密度花瓣边缘依旧刀锋般锐利。

---

### 案例 3 · 双引擎对决：纯平涂分层（3D 打印） vs 真 SVG 渐变（商业平面设计）
<p align="center">
  <img src="docs/showcase/case3_dual_mode_gradient.jpg" alt="案例 3A：油画厚涂明暗人像 — 纯平涂分层 vs 真 SVG 渐变" width="100%" />
</p>
<p align="center">
  <img src="docs/showcase/case3b_dual_mode_portrait.jpg" alt="案例 3B：二次元细腻肤色与丝滑腮红 — 纯平涂分层 vs 真 SVG 渐变" width="100%" />
</p>

- **实测亮点（双风格一图两用）**：
  - **案例 3A · 厚涂油画明暗人像（`576×1024`）**：
    - **纯平涂分层**（中）：收敛为 **`53` 色 / `407.1 KB`** 雕塑感平涂色阶（PSNR `28.81 dB` · `8.96s`），零重叠路径直通 Lumina 3D 多色浮雕/透光片打印；
    - **真 SVG 渐变**（右）：自动拟合 **`112` 个 `<linearGradient>` + `123` 个 `<radialGradient>`**（PSNR 飙升 `+3.18 dB` 至 **`31.99 dB`** · `552.3 KB`），暗部氛围虚化与面部柔光过渡丝滑还原油画质感，无限放大零断层；
  - **案例 3B · 二次元细腻肤色与丝滑腮红（`682×1024`）**：
    - **纯平涂分层**（中）：压缩为 **`89` 色 / `720.1 KB`** 干净赛璐璐分阶（PSNR `28.62 dB` · `12.06s`），极细飘逸黑发丝与金饰流苏完整不粘连；
    - **真 SVG 渐变**（右）：原生拟合 **`257` 线性 + `141` 径向渐变**（PSNR **`29.65 dB`** · `954.9 KB`），双颊腮红晕染、肌肤珠光高光与黑绸反光丝滑无阶梯，发丝线条依旧锐利可编辑。

---

### 案例 4 · 0 MB 自动抠图去底（白底白衣防漏）+ 等距纯白模切厚边
<p align="center">
  <img src="docs/showcase/case4_matting_border.jpg" alt="案例 4：A4 白底白衣 0 MB 自动抠图与 14px 纯白模切厚边" width="100%" />
</p>

- **实测亮点**：针对传统抠图最头疼的**纯白背景 + 白色和服 + 极细银月弧环**，**0 MB 零权重自动抠图**借助 V5 线条防漏墙精准剥离背景而不吞噬白衣一丝一毫；同时可一键生成 **`14 px` 等距纯白/任意色模切厚边**（纯平涂与真渐变双模式均恒定纯色零污染），直接用于贴纸、亚克力立牌与 3D 挂件。

---

### 案例 5 · 压损 JPG 0 MB 结构化修复 & 暗底霓虹彩带 5× 微距重构
<p align="center">
  <img src="docs/showcase/case5_jpg_neon_star.jpg" alt="案例 5：STAR 压损 JPG 0 MB 修复与暗底霓虹彩带" width="100%" />
</p>

- **实测亮点**：原始 `896×1344` 压损 JPG 存在明显的块效应、色彩渗色与暗底杂色光晕；经过 **0 MB V5 先行结构化重建** 后，5× 放大 `From the Sky` 霓虹彩带字体与发光星芒，边缘平滑连续、无杂色毛刺、无红线串色，压缩为 **`145` 色 / `2.44 MB`** 纯净矢量（`27.09s`）。

---

### 案例 6 · 零重叠共享边界拓扑线框 & 四档渐进分层（低 / 中 / 高 / 极致）
<p align="center">
  <img src="docs/showcase/case6_wireframe_tiers.jpg" alt="案例 6：零重叠共享拓扑线框与四档渐进分层" width="100%" />
</p>

- **实测亮点**：
  - **左图（共享半边拓扑线框）**：相邻色块的公共边仅拟合一次 `L/A/Q/C` 曲线并解析精确反转复用，相邻色块重叠面积严格为 **`0.0 px²`**，彻底杜绝切片软件层厚冲突；
  - **右图（四档渐进分层）**：`低 (≤3 阶 · 51 色)` → `中 (≤5 阶 · 57 色)` → `高 (≤8 阶 · 67 色)` → `极致 (≤14 阶 · 99 色)`，**四档锁定完全一致的锐利线条保护**，按需控制色数与平滑度（PSNR 由 `31.93 dB` 平滑升至 `37.65 dB`）。

---

<a id="features"></a>

## 🧩 三、核心特性一览

| 维度 | v3.3.1 实现能力 |
| :--- | :--- |
| **输出模式** | **纯平涂分层（默认）**：顶层扁平 `<path fill="#rrggbb" fill-rule="evenodd" stroke="none"/>`（零 `<g>` / 零 `<defs>`），直通 Lumina Studio；<br>**真 SVG 渐变**：原生 `<linearGradient>` + 圆形/焦点/椭圆 `<radialGradient>` + 无接缝平滑叠加层，支持自定义 `渐变合并 RMSE 阈值`。 |
| **四档分阶控制** | **低 (`low`)** `≤3 阶 / 56c` · **中 (`medium`)** `≤5 阶 / 88c` · **高 (`high`, 推荐)** `≤8 阶 / 128c` · **极致 (`ultra`)** `≤14 阶 / 224c`（全档严格遵循色数上限，线条保护四档一致）。 |
| **细节与打印微调** | 支持 **最小区块合并 (`min_region_area`, `0–200 px²`)** 与 `自动 (0) / 4 / 8 / 20` 快捷预设：`0` 智能清除杂色碎帽同时保护鼻尖黑点与瞳孔高光，`>0` 迭代吸收不可打印微碎块；支持透明 PNG / WebP / GIF / `RGB+tRNS` 全格式透明底保留。 |
| **智能去底与厚边** | **0 MB 自动抠图去底**（纯色 / 渐变 / 假棋盘格，可选是否去除封闭内孔与容差）+ **等距自定义有色厚边**（`1–60 px`，内置色盘与 5 组快捷色）。 |
| **双轨跨平台加速** | 便携 baseline `x86-64` C++17 DLL（Windows）& 原生 `arm64 / x86_64` `.dylib`（macOS）+ ONNX Runtime（CUDA / DirectML / CPU FP32 一致）；设置 `LUMINA_DISABLE_CPP=1` 可随时切换 100% 纯 Python 参考实现。 |
| **自动更新机制** | 内置双轨更新器（`core/updater.py`）：小版本与**同版本号补丁热更新（`RELEASE_BUILD`）**均可在 WebUI 顶部一键下载 **~618 KB** 增量包、SHA-256 校验、独立进程替换并无缝重启，永不重下模型与运行时。 |

---

<a id="install"></a>

## 🚀 四、开箱即用安装指南

前往 **[GitHub Releases 最新版页面](https://github.com/KasoluINT/Lumina-IMTVec/releases/latest)** 按平台下载对应安装包：

### 1. Windows（强烈推荐免环境绿色便携版 · 零 Python / 零联网 / 免加速）
- **免环境绿色整合包（推荐）**：下载 `Lumina-IMTVec-v3.3.1-windows-portable.zip`（约 `172 MB`，内置 Python 3.12 与全部离线依赖 + ONNX 权重 + C++17 加速库）。解压到任意目录（支持中文路径与 U 盘），**直接双击 `start_webui.bat`** 即可自动打开 `http://127.0.0.1:8092`。
- **已有 Python 环境的轻量包**：下载 `Lumina-IMTVec-v3.3.1-windows.zip`（约 `15.6 MB`），双击 `start_webui.bat`（优先复用本机就绪环境，缺失依赖时默认走清华 PyPI 镜像自动安装）。

### 2. macOS（Apple Silicon M1–M4 / Intel 免环境便携版）
- **Apple Silicon（M1 / M2 / M3 / M4）**：下载 `Lumina-IMTVec-v3.3.1-macos-arm64-portable.tar.gz`；
- **Intel Mac**：下载 `Lumina-IMTVec-v3.3.1-macos-x86_64-portable.tar.gz`；
- 解压后双击 **`start_webui.command`** 即可启动（零 Python 零联网）。
- **首次运行 Gatekeeper 提示**：因开源项目未经 Apple 付费签名公证，若系统提示“无法验证开发者”，在解压目录打开终端执行一次：
  ```bash
  xattr -cr .
  ```
  重新双击 `start_webui.command`（或运行 `./start_webui.sh`）即可永久放行。

### 3. 已安装旧版用户（WebUI 一键增量热更新 · 仅 ~618 KB）
- 已安装 **`v3.2.x / v3.3.0 / v3.3.1 (旧 build)`** 的 Windows 便携版、macOS 便携版与轻量版用户，直接打开现有 WebUI，点击顶部绿色 **「一键下载并安装」** 横幅（或点击顶栏版本号胶囊强制检查更新），即可全自动原地升级且完整保留 `runtime/`、`weights/` 与历史记录。

---

<a id="architecture"></a>

## 🔬 五、技术架构与实测基准

```mermaid
flowchart LR
    A["输入图像 (PNG/JPG/WebP/GIF)"] --> B["V5 双阶段线条骨架 CNN<br/>1x 原图先行锁死细线与轮廓"]
    B --> C["0 MB 物理结构修复<br/>无振铃 2x · 4:2:0 对齐 · 测地线平滑 · 2D 冲击锐化"]
    C --> D["自判式线条净化 & S-CIELAB / JND 感知分色<br/>抗珠串 · 细颈缝合 · 软边界逆 PSF 校准"]
    D --> E{"输出模式 & 后处理"}
    E -->|"纯平涂分层 (默认)"| F["Lumina 3D 原生顶层零 &lt;g&gt; 扁平 SVG<br/>+ 可选 0 MB 自动抠图 / 等距纯色厚边"]
    E -->|"真 SVG 渐变"| G["原生线性 / 焦点 / 椭圆径向渐变 SVG<br/>+ 可选 0 MB 自动抠图 / 等距纯色厚边"]
    F --> H["共享半边平面拓扑图 + 批量 L/A/Q/C 曲线拟合<br/>重叠面积 0.0 px² · C++17 / Python 双轨"]
    G --> H
```

### `v3.3.1` 实机跑分参考（Windows · C++17 + ONNX）

| 样例 | 分辨率 | 模式 / 档位 | 区域数 | 色数 / 渐变数 | PSNR | SVG 体积 | 耗时 |
| :--- | :---: | :--- | ---: | :--- | ---: | ---: | ---: |
| **Melon Mousse**（高密海报） | `896×1600` | 纯平涂 · 高档 | `2,831` | `72` 色 | `25.93 dB` | `2.38 MB` | `28.6s` |
| **A6**（白发极细线+彩结） | `1248×1889` | 纯平涂 · 高档 | `7,621` | `218` 色 | `25.26 dB` | `5.41 MB` | `57.7s` |
| **油画明暗人像**（案例 3A） | `576×1024` | 纯平涂 · 高档 | `489` | `53` 色 | `28.81 dB` | `407.1 KB` | `9.0s` |
| **油画明暗人像**（案例 3A 真渐变） | `576×1024` | **真 SVG 渐变 · 高档** | `418` | **`112` 线 + `123` 径** | **`31.99 dB`** | `552.3 KB` | `13.1s` |
| **细腻肤色人像**（案例 3B） | `682×1024` | 纯平涂 · 高档 | `976` | `89` 色 | `28.62 dB` | `720.1 KB` | `12.1s` |
| **细腻肤色人像**（案例 3B 真渐变） | `682×1024` | **真 SVG 渐变 · 高档** | `895` | **`257` 线 + `141` 径** | **`29.65 dB`** | `954.9 KB` | `21.0s` |
| **STAR**（暗底压损 JPG） | `896×1344` | 纯平涂 · 高档 | `3,287` | `145` 色 | `24.92 dB` | `2.44 MB` | `27.1s` |
| **A5**（Q 版贴纸四档对比） | `1600×1600` | 低 / 中 / 高 / 极致 | `1,043`–`1,273` | `51` / `57` / `67` / `99` 色 | `31.93`–`37.65 dB` | `1.0`–`1.2 MB` | `30`–`44s` |

<details>
<summary><b>展开查看：开发者模式与双轨回归测试说明</b></summary>

- **源码运行**：安装 `requirements.txt` 并将最新 Release 中的 4 个精简 ONNX 权重（`line_boundary_v5.onnx`、`line_refiner_v5_stage2.onnx`、`boundary_contour_v4.onnx`、`meta_param_predictor.onnx`）放入 `weights/` 即可运行 `python -B webui.py --port 8092`。
- **双轨切换**：默认启用便携 C++17 加速库；如需在纯 Python 模式下调试算法或验证数值一致性，运行前设置环境变量 `LUMINA_DISABLE_CPP=1`（或 `LIMTVEC_DISABLE_CPP=1`）。
- **契约单测（20/20）**：
  ```bash
  python -B webui.py --check-only
  python -B tests/test_subpixel_v3.py
  LUMINA_DISABLE_CPP=1 python -B tests/test_subpixel_v3.py
  ```

</details>

---

<a id="cli"></a>

## 💻 六、命令行 CLI

```bash
# 1. 纯平涂分层（Lumina 3D 打印默认）
python cli.py input.png -o output_flat.svg --tier high --gradient solid --profile lumina

# 2. 真 SVG 渐变 + 0 MB 自动抠图去底 + 12px 纯白模切厚边（贴纸 / 商业平面设计）
python cli.py input.jpg -o output_grad.svg --tier high --gradient svg_gradient --profile standard \
  --auto-matting --border-width 12 --border-color "#ffffff"
```

| 参数 | 可选值 | 默认值 | 说明 |
| :--- | :--- | :---: | :--- |
| `--tier` | `low` / `medium` / `high` / `ultra` | `high` | 渐变分阶 / 停点精度档位（`≤3/5/8/14` 阶或 `≤5/7/9/13` 停点） |
| `--gradient` | `solid` / `svg_gradient` | `solid` | `solid` 纯平涂分层（Lumina 3D）；`svg_gradient` 真 SVG 渐变 |
| `--profile` | `auto` / `lumina` / `standard` | `auto` | `solid` 自动启用 `lumina` 顶层零 `<g>` 扁平结构 |
| `--colors` | `8..256` | 按档位 | 手动覆盖调色板上限（真渐变模式下为基础色块上限） |
| `--tol` | `0.10..1.50` | 按档位 | 共享边界 `L/A/Q/C` 曲线拟合误差上限（px） |
| `--max-grad-rmse` | `2.0..14.0` | 按档位 | 仅 `svg_gradient` 生效，控制平滑渐变域合并容差 |
| `--preprocess` | `auto` / `light` / `standard` / `off` | `auto` | 0 MB V5 先行结构化无断线修复模式 |
| `--auto-matting` | 开关（配 `--keep-holes` / `--matting-tol`） | 关闭 | 开启 0 MB V5 防漏自动抠图去底 |
| `--border-width` / `--border-color` | `0..60` / `#rrggbb` | `0` / `#ffffff` | 为透明底或自动抠图成品生成等距纯色模切厚边 |
| `--gap-filler` | `1.0` / `0.0` | `1.0` | `>0` 启用防渲染微缝底层（Lumina 自动剥离）；`0.0` 输出零描边 |

---

## 🙏 致谢与许可证

- **上游致谢（Acknowledgements）**：本项目早期演化自开源项目 **[Lumina-Vec](https://github.com/MESFET5198/Lumina-Vec)**（`Copyright 2026 MESFET5198`，Apache License 2.0），现已全面重写核心 V5 神经网络、亚像素共享半边拓扑引擎、C++17 加速内核、商业级真 SVG 渐变引擎与 Apple HIG WebUI；完整保留上游 [LICENSE-APACHE-2.0](LICENSE-APACHE-2.0) 与 [NOTICE](NOTICE) 声明，向原作者致以诚挚感谢。
- **双重许可协议**：
  - **源代码**：采用 **Apache License 2.0** 开源（详见 [LICENSE-APACHE-2.0](LICENSE-APACHE-2.0)）。
  - **自研 ONNX 模型权重与视觉样例**：严格**仅限非商业学习与研究使用**，禁止任何形式的商用或商用参考（详见 [LICENSE](LICENSE)、[COMMERCIAL-LICENSE.md](COMMERCIAL-LICENSE.md) 与 [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)）。
