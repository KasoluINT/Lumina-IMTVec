# Lumina-IMTVec v2.0.0 — Architecture & Mathematical Specification

## 1. System Overview

Lumina-IMTVec v2.0.0 formulates illustration-to-SVG vectorization as a **two-layer, strictly zero-overlap planar topological compilation** driven by a unified 25-channel structured neural field (`BoundaryContourNetV4`, ONNX) and a Stage-2 thin-line center refiner (`heatmap_refiner_stage2.onnx`).

- **Layer 1 (`data-layer="color"`)**: Disjoint flat-color compartments compiled from a shared half-edge boundary graph (`color_overlap_area == 0.0 px²`), with localized color-island carving and gradient-envelope protection.
- **Layer 2 (`data-layer="ink"`)**: Continuous `2×` sRGB-calibrated closed Cubic Bézier ink ribbons with G1-smooth contours, preserved `C0` sharp corners, and physically unmixed source ink colors.

---

## 2. Core Mathematical Formulations

### 2.1 25-Channel Structured Neural Field (`BoundaryContourNetV4`)
For an input RGB image $I \in [0, 1]^{H \times W \times 3}$, the network outputs $F \in \mathbb{R}^{25 \times H \times W}$:

- **Sub-pixel boundary offset vector** $(\Delta x, \Delta y)$ from channels $(c_4, c_5)$:
  $$\Delta x = (c_4 - 0.5) \cdot S_{\text{off}}, \quad \Delta y = (c_5 - 0.5) \cdot S_{\text{off}}, \quad S_{\text{off}} = 24.0\text{ px}$$
- **Direction-invariant tangent** $(\cos 2\theta, \sin 2\theta)$ from channels $(c_6, c_7)$:
  $$\theta = \frac{1}{2}\operatorname{atan2}(2 c_7 - 1,\; 2 c_6 - 1), \quad \mathbf{t} = (\cos\theta, \sin\theta), \quad \mathbf{n} = (-\sin\theta, \cos\theta)$$
- **Curvature magnitude** $|\kappa|$ from channels $(c_{17}, c_{18})$ with characteristic radius $R_0$:
  $$|\kappa| = \frac{\sqrt{k_x^2 + k_y^2}}{R_0}$$
- **Dedicated 4-channel ink head** (`ch 21..24`): `ink_cov`, `ink_edge`, `ink_center`, and local ink half-width $h_w = c_{24} \cdot H_{\max}$.

### 2.2 Stage-1 / Stage-2 Centerline Fusion
To recover sub-pixel diagonal hairlines without inflating Stage-2 stroke walls:
$$p_{\max 3} = \operatorname{dilate}_{3\times 3}(p^{(2)}_{\text{ctr}})$$
$$p^{\text{fused}}_{\text{ctr}} = \begin{cases} \max\!\left(p^{(2)}_{\text{ctr}},\; 0.90\,p^{(1)}_{\text{ctr}}\right), & p_{\max 3} < 0.45 \;\land\; \left(p_{\text{cov}} \ge 0.22 \;\lor\; (p_{\text{bnd}} \ge 0.70 \land p^{(1)}_{\text{ctr}} \ge 0.18)\right) \\ p^{(2)}_{\text{ctr}}, & \text{otherwise} \end{cases}$$

### 2.3 Orthogonal-Projection Color-Valley Detector (Zero False Step-Edge Slivers)
Let $\mathbf{c}(\mathbf{x}) \in \mathbb{R}^3$ be the pixel's OKLab vector at `2×` resolution, and let $\mathbf{c}_+ = \mathbf{c}(\mathbf{x} + s_n \mathbf{n})$, $\mathbf{c}_- = \mathbf{c}(\mathbf{x} - s_n \mathbf{n})$ be samples along the local normal $\mathbf{n}$ at adaptive step $s_n = \operatorname{clip}(\max(1.4 h_w, 2.5), 2.5, 7.0)$.

In chroma-weighted OKLab space $\mathbf{w} = (1, 2, 2)$, define $\tilde{\mathbf{v}} = \mathbf{w} \odot (\mathbf{c}_- - \mathbf{c}_+)$ and $\tilde{\mathbf{d}} = \mathbf{w} \odot (\mathbf{c} - \mathbf{c}_+)$. Project $\mathbf{c}$ onto the linear anti-aliasing transition segment $[\mathbf{c}_+, \mathbf{c}_-]$:
$$t^* = \operatorname{clip}\!\left(\frac{\langle \tilde{\mathbf{d}}, \tilde{\mathbf{v}} \rangle}{\max(\|\tilde{\mathbf{v}}\|_2^2, 10^{-6})},\; 0,\; 1\right), \quad \mathbf{c}_{\text{proj}} = \mathbf{c}_+ + t^*(\mathbf{c}_- - \mathbf{c}_+)$$
$$V_{\text{color}}(\mathbf{x}) = d_{\text{OKLab}, w=2}\!\left(\mathbf{c}(\mathbf{x}),\; \mathbf{c}_{\text{proj}}\right)$$
On any 1-sided anti-aliased step edge, $\mathbf{c}(\mathbf{x})$ lies on $[\mathbf{c}_+, \mathbf{c}_-]$ so $V_{\text{color}} \approx 0$; on a genuine colored/dark dividing line between two fills, $V_{\text{color}}$ preserves full color contrast.

### 2.4 50% sRGB Anti-Aliased Ink Field & Physical Source-Ink Unmixing
Given local morphological closing surround luminance $Y_{\text{sur}}(\mathbf{x})$ and ink anchor luminance $Y_{\text{ink}}$, the calibrated sRGB ink opacity is:
$$\alpha_{\text{sRGB}}(\mathbf{x}) = \operatorname{clip}\!\left(\frac{Y_{\text{sur}}(\mathbf{x}) - Y(\mathbf{x})}{\max(Y_{\text{sur}}(\mathbf{x}) - \min(Y_{\text{ink}}, 0.12), 0.16)},\; 0,\; 1\right), \quad \alpha_{\text{cal}} = \operatorname{clip}\!\left(\frac{\alpha_{\text{sRGB}} - 0.07}{0.93},\; 0,\; 1\right)$$
On the 1-px (`2×`) confirmed-ink AA collar (`gate_cnn_dil`), allowing $L \le 0.66 \land (L_{\text{sur,med}} - L) \ge 0.08$ lets the level-set $f_{\text{smooth}} = 0.50$ cross the exact 50% sRGB geometric boundary (where OKLab $L \approx 0.60$).

For anti-aliased thin strokes blended over a pastel background $\mathbf{B}_{\text{lin}}$, the true linear-light ink color is verified by ray projection onto the anchor ray $\mathbf{v} = \mathbf{A}_{\text{lin}} - \mathbf{B}_{\text{lin}}$:
$$\alpha_{\text{ray}} = \frac{\langle \mathbf{T}_{\text{lin}} - \mathbf{B}_{\text{lin}}, \mathbf{v} \rangle}{\|\mathbf{v}\|_2^2}, \quad \hat{\mathbf{T}}_{\text{lin}} = \operatorname{clip}\!\left(\mathbf{B}_{\text{lin}} + \operatorname{clip}(\alpha_{\text{ray}}, 0, 1)\mathbf{v},\; 0,\; 1\right)$$
When $d_{\text{OKLab}, w=2}(\mathbf{T}, \hat{\mathbf{T}}) \le 0.045$, the stroke is identified as an anti-aliased neutral anchor stroke and promoted back to the main ink anchor without pastel chroma pollution.

### 2.5 Taubin Zero-Shrinkage Fairing & G1 Cubic Bézier Merging
Boundary chains between locked `C0` corners and planar junctions undergo Taubin $(\lambda, \mu)$ smoothing ($\lambda = 0.24$, $\mu = -0.246$), followed by Newton-reparameterized Schneider cubic Bézier fitting:
$$\mathbf{B}(u) = (1-u)^3 \mathbf{P}_0 + 3(1-u)^2 u \mathbf{P}_1 + 3(1-u) u^2 \mathbf{P}_2 + u^3 \mathbf{P}_3, \quad u \in [0, 1]$$
On `layer="ink"`, consecutive G1-continuous cubics ($\hat{\mathbf{t}}_{\text{out}} \cdot \hat{\mathbf{t}}_{\text{in}} \ge 0.996$) are merged via closed-form $2\times 2$ least-squares tangent-scale solving whenever max deviation $\le 0.22\text{ px}$.
