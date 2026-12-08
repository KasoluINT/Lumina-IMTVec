# Lumina-IMTVec · Subpixel-Vec (v3.0.0)

**Lumina-IMTVec v3.0.0**（下级工程：`Lumina-Subpixel-Vec`）是全新架构重构的**亚像素共享边界平面矢量化引擎**。

相比 v2.x 双层独立墨线方案，v3.0.0 彻底移除独立墨线提取与骨架限宽逻辑，**仅依托一阶 V4 神经边界场 (`boundary_contour_v4.onnx`) 与原图超分去噪预处理 (`Real-CUGAN`)**，通过单层统一共享边界平面拓扑拟合实现高还原度、平滑曲线与可控渐变分阶的 SVG 输出。

---

## 核心特性

- **一阶 V4 CNN 引导亚像素共享边界拓扑**
  - CIE 线性趾部（linear-toe）OKLab 感知空间 + 调色板去重，彻底消除纯黑噪点碎裂；
  - 边界阻断双尺度金字塔各向异性梯度扩散，抹平厚涂/JPEG 斑驳同时 100% 保护发丝、瞳孔与细线；
  - 先平滑后检角 + 原始 2× 图像双线性 50% 等值线亚像素拉齐 + 耦合式 T 结点主轮廓平滑；
  - 共享链级 `L`（直线）/ `A`（圆弧）/ `Q`（二次贝塞尔）/ `C`（三次贝塞尔）多图元拟合与解析精确反转，实现零重叠拓扑拼合。
- **四档单区渐变分阶控制（低 / 中 / 高 / 极致）**
  - **低 (`low`)**：单块渐变区域最多 **≤ 3 阶**（赛璐璐硬分层 / 3D 分色友好）；
  - **中 (`medium`)**：单块渐变区域最多 **≤ 5 阶**（均衡柔和动漫分层）；
  - **高 (`high`，默认)**：单块渐变区域最多 **≤ 8 阶**（细腻腮红、肌肤与发丝）；
  - **极致 (`ultra`)**：单块渐变区域最多 **≤ 14 阶**（局部 1D 色彩 PCA 微阶细分 / 最多 12 色标真渐变）。
- **双渐变输出模式 + 跨浏览器无缝渲染**
  - **纯色平滑分层 (`solid`)**：严格纯色 `<path fill="#...">`，零 `<defs>` 渐变标签，100% 兼容平面分色与 3D 打印；
  - **真 SVG 矢量渐变 (`svg_gradient`)**：三阶段 V4 软缝验证合并（穹顶高光优先 → O(1) 2D 线性 RAG → 多色标收口），输出标准 SVG 1.1 `<linearGradient>` 与 PCA 椭圆 `<radialGradient>`；
  - **无缝抗锯齿补缝底层 (`gap_filler_width=1.0`)**：消除内置浏览器/WebView 共享边界抗锯齿细缝，且 WebUI 支持一键剥离描边导出纯填充零描边 SVG。
- **可移植 C++17 原生加速 (`_subpixel_accel_cpp.dll`)**
  - 采用 `-target x86_64-windows-gnu -mcpu=x86_64` 基准指令集编译（零 AVX/SIGILL 崩溃），加速 Potts MRF、边界阻断扩散、平面半边拓扑图与 T 结点平滑、多图元拟合，非 ONNX 阶段提速 15×–37×（附自动纯 Python 回退）。
- **全新重设计的现代 WebUI + CLI**
  - 支持拖拽/`Ctrl+V` 粘贴上传、真 400%+ 矢量重栅格化缩放、拉帘对比、共享拓扑线框视图、历史记录持久化与非阻塞 GitHub 更新提醒。

---

## 快速启动（Windows）

双击运行 `start_webui.bat`，脚本会优先复用本机已就绪的 Python 环境（不重复下载依赖），若为全新环境则自动初始化隔离 `.venv` 并启动浏览器打开 `http://127.0.0.1:8092`。

### 命令行调用（CLI）

```bash
python cli.py input.png -o output.svg --tier high --gradient svg_gradient --gap-filler 1.0 --preprocess auto
```

| 参数 | 可选值 | 默认值 | 说明 |
| :--- | :--- | :---: | :--- |
| `--tier` | `low` / `medium` / `high` / `ultra` | `high` | 单区渐变最多分阶档位（≤3 / ≤5 / ≤8 / ≤14 阶） |
| `--gradient` | `solid` / `svg_gradient` | `svg_gradient` | 纯色平滑分层 或 真 SVG 线性/椭圆径向渐变 |
| `--gap-filler` | 浮点数（如 `1.0` / `0.0`） | `1.0` | 抗锯齿无缝补缝底层宽；`0.0` 为纯填充无描边 |
| `--preprocess` | `auto` / `light` / `heavy` / `off` | `auto` | Real-CUGAN 超分去噪预处理模式 |

---

## 许可证

沿用 `Lumina-IMTVec` 双重许可协议（详见 `LICENSE`、`LICENSE-APACHE-2.0`、`COMMERCIAL-LICENSE.md`、`THIRD_PARTY_LICENSES.md`）。
