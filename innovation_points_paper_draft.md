# COGUNO 三个创新点论文草稿

这份草稿基于当前代码实现整理，目标是给论文写作直接提供可用描述。  
为了和代码保持一致，下面默认采用**行向量**记号：点坐标写成 \(p \in \mathbb{R}^{1\times 3}\)，刚体变换在代码中的形式为

\[
p' = (p - t)R.
\]

其中，query 表示观测点云，reference 表示模板/参考点云。

---

## 1. 基于 DINOv3 的跨视图特征交互编码

### 1.1 核心思想

现有方法通常先独立提取 query 和 reference 的图像特征，再在后续匹配阶段建立跨视图关系。我们的第一点创新在于：**将跨视图交互前移到视觉特征编码阶段**。具体地，我们以 DINOv3 提取的 patch token 为基础，在 token 级别引入双向 cross-attention，使 query token 与 reference token 在进入点级匹配前就完成显式信息交换。

这使得网络输出的不再是两个彼此独立的视觉描述子，而是**已经结合另一视图上下文进行调制的跨视图特征**。

### 1.2 数学形式

设 DINOv3 backbone 提取到的 query/reference token 分别为

\[
Q^{(0)} \in \mathbb{R}^{N_q \times d}, \qquad R^{(0)} \in \mathbb{R}^{N_r \times d}.
\]

在第 \(l\) 个 cross-view block 中，先做 layer normalization，再做双向 cross-attention：

\[
\tilde Q^{(l)} = \mathrm{LN}(Q^{(l)}), \qquad \tilde R^{(l)} = \mathrm{LN}(R^{(l)}),
\]

\[
\Delta Q^{(l)} = \mathrm{MHA}_{q\leftarrow r}\!\left(\tilde Q^{(l)}, \tilde R^{(l)}, \tilde R^{(l)}\right),
\]

\[
\Delta R^{(l)} = \mathrm{MHA}_{r\leftarrow q}\!\left(\tilde R^{(l)}, \tilde Q^{(l)}, \tilde Q^{(l)}\right).
\]

随后用残差连接与前馈网络更新：

\[
Q^{(l+1)} = Q^{(l)} + \Delta Q^{(l)} + \mathrm{FFN}\!\left(\mathrm{LN}(Q^{(l)} + \Delta Q^{(l)})\right),
\]

\[
R^{(l+1)} = R^{(l)} + \Delta R^{(l)} + \mathrm{FFN}\!\left(\mathrm{LN}(R^{(l)} + \Delta R^{(l)})\right).
\]

最终得到跨视图增强后的 token \(Q^{(L)}, R^{(L)}\)，再恢复为 pixel-level feature map，并根据采样索引抽取为点级特征，送入 coarse/fine matching 模块。

### 1.3 对应代码

- 编码器主体：`core/COG/model/oneref_feature_extraction_dinov3.py`
- 核心模块：
  - `ViTCrossViewEncoderOneRef`
  - `_CrossViewTokenLayer`
  - `CrossViewAttentionBlock`

### 1.4 论文式表述建议

可以写成：

> We introduce a cross-view DINOv3 encoder that performs explicit bidirectional token interaction between the query and reference images before point matching. Instead of treating the two views independently during feature extraction, our encoder injects cross-view context at the token level, yielding view-aware dense descriptors that are better aligned for downstream correspondence estimation.

---

## 2. 跨视图编码下的结构保持正则化

### 2.1 核心思想

跨视图 attention 虽然能够增强跨视图关联，但也可能破坏单视图内部原有的语义/结构关系。为此，我们引入第二个创新点：**结构保持正则化（structure-preserving regularization）**。  

其核心思想是：把原始 DINO patch 特征当作 teacher，把 cross-view attention 后的 patch 特征当作 student，不直接约束二者逐点相等，而是约束**单视图内部的相似性结构**保持一致。这样既允许跨视图交互改变表示，又避免表示坍塌或原有局部结构被过度扰动。

### 2.2 数学形式

设 query/reference 的原始 DINO patch 特征分别为

\[
D^q = [d_1^q,\dots,d_{N_q}^q], \qquad D^r = [d_1^r,\dots,d_{N_r}^r],
\]

cross-view attention 后的 patch 特征为

\[
S^q = [s_1^q,\dots,s_{N_q}^q], \qquad S^r = [s_1^r,\dots,s_{N_r}^r].
\]

首先对 teacher 特征构造单视图内相似度矩阵：

\[
M_D^q(i,j) = \left\langle \frac{d_i^q}{\|d_i^q\|_2}, \frac{d_j^q}{\|d_j^q\|_2} \right\rangle,
\qquad
M_D^r(i,j) = \left\langle \frac{d_i^r}{\|d_i^r\|_2}, \frac{d_j^r}{\|d_j^r\|_2} \right\rangle.
\]

然后按代码实现，对每个 batch 内的 teacher 相似矩阵做均值中心化并加入 bias：

\[
\bar M_D^q = M_D^q - \mathrm{mean}(M_D^q),
\qquad
\bar M_D^r = M_D^r - \mathrm{mean}(M_D^r).
\]

对 student 特征构造相似矩阵并截断为非负：

\[
M_S^q(i,j) = \max\!\left(
\left\langle \frac{s_i^q}{\|s_i^q\|_2}, \frac{s_j^q}{\|s_j^q\|_2} \right\rangle, 0
\right),
\]

\[
M_S^r(i,j) = \max\!\left(
\left\langle \frac{s_i^r}{\|s_i^r\|_2}, \frac{s_j^r}{\|s_j^r\|_2} \right\rangle, 0
\right).
\]

于是 query 侧结构损失写为

\[
\mathcal{L}_{\text{struct}}^{q}
=
\frac{1}{N_q^2}
\sum_{i,j}
\Big[
-
\big(\bar M_D^q(i,j)-b\big)\,
M_S^q(i,j)
\Big]
 + (1-b),
\]

reference 侧同理：

\[
\mathcal{L}_{\text{struct}}^{r}
=
\frac{1}{N_r^2}
\sum_{i,j}
\Big[
-
\big(\bar M_D^r(i,j)-b\big)\,
M_S^r(i,j)
\Big]
 + (1-b),
\]

最终损失为

\[
\mathcal{L}_{\text{struct}}

=
\frac{1}{2}
\left(
\mathcal{L}_{\text{struct}}^{q}
+
\mathcal{L}_{\text{struct}}^{r}
\right).
\]

其中 \(b\) 对应代码中的 `self_bias`。

### 2.3 直观解释

这个损失鼓励：

- 若 teacher 中两个 patch 在单视图内相似，则 student 中它们也应保持较高相似性；
- 若 teacher 中它们本来不相似，则 student 不应无约束地把它们拉得过近；
- 因而 cross-view attention 被限制在“增强跨视图关系”的同时，不破坏单视图内部结构。

换句话说，这一项不是直接监督跨视图对齐，而是**控制跨视图交互的副作用**。

### 2.4 对应代码

- 调用位置：`core/COG/model/oneref_feature_extraction_dinov3.py`
- 实现位置：`core/COG/cogs/loss.py`
  - `compute_stego_structure_loss`
  - `loss_stego`

### 2.5 论文式表述建议

可以写成：

> To prevent cross-view attention from collapsing the original intra-view representation structure, we introduce a structure-preserving regularization. Raw DINO patch features are treated as teacher descriptors, while post-attention patch features are treated as student descriptors. We align their intra-image similarity structures rather than their raw embeddings, thereby preserving the semantic geometry of each individual view while still allowing cross-view information exchange.

---

## 3. 基于 ROC 坐标监督的几何对应学习

### 3.1 核心思想

第三个创新点是：除了常规的 matching / overlap supervision，我们进一步让 coarse 和 fine 两个阶段都显式回归一个**ROC 坐标空间**中的点坐标。  

这意味着网络不只是学习“哪个点和哪个点相似”，而是学习“这个点在一个几何一致的参考坐标空间里应该落在哪里”。因此，特征学习从纯相似性判别扩展为**带坐标语义的几何对应学习**。

### 3.2 数学形式

设 query 点云为 \(\{p_i^q\}\)，reference 点云为 \(\{p_j^r\}\)。  
设 ground-truth 相对位姿为 \((R^\*, t^\*)\)，代码中先把平移按物体半径 \(r\) 做归一化：

\[
\tilde t^\* = \frac{t^\*}{r}.
\]

在代码的行向量约定下，query 点变换到 reference 坐标系中为

\[
\tilde p_i^q = (p_i^q - \tilde t^\*) R^\*.
\]

接着，引入一个 ROC 变换矩阵 \(S_{\text{ref}}\)，其作用写成

\[
\mathcal{T}_{\text{ROC}}(x)
=
x\,S_{\text{ref},1:3,1:3}^{\top}
+
S_{\text{ref},1:3,4}.
\]

于是 coarse/fine 两阶段共享同样的 ROC 监督目标：

\[
u_i^q = \mathcal{T}_{\text{ROC}}(\tilde p_i^q), \qquad
u_j^r = \mathcal{T}_{\text{ROC}}(p_j^r).
\]

网络从对应阶段的特征中预测 ROC 坐标：

\[
\hat u_i^q = h_q(f_i^q), \qquad
\hat u_j^r = h_r(f_j^r),
\]

其中 \(h_q, h_r\) 分别对应 `roc_query_head` 和 `roc_reference_head`。

损失函数采用 smooth L1：

\[
\mathcal{L}_{\text{ROC}}^{q}
=
\frac{1}{N_q}\sum_i
\mathrm{SmoothL1}(\hat u_i^q, u_i^q),
\]

\[
\mathcal{L}_{\text{ROC}}^{r}
=
\frac{1}{N_r}\sum_j
\mathrm{SmoothL1}(\hat u_j^r, u_j^r),
\]

最终为

\[
\mathcal{L}_{\text{ROC}}
=
\frac{\lambda_{\text{ROC}}}{2}
\left(
\mathcal{L}_{\text{ROC}}^{q}
+
\mathcal{L}_{\text{ROC}}^{r}
\right).
\]

代码中 coarse 和 fine 都有同样结构，因此该监督作用于两级匹配过程。

### 3.3 作用机制

这项设计的意义在于：

1. 它为点特征注入了**显式几何坐标语义**；
2. 它降低了仅凭余弦相似度学习对应时可能出现的语义漂移；
3. 它帮助 coarse/fine 两级模块共享一个更稳定的几何参考空间。

因此，ROC supervision 可以被理解为一种**几何可解释的辅助任务**，用于增强 correspondence learning 的稳定性和位姿敏感性。

### 3.4 对应代码

- coarse：`core/COG/model/oneref_predator_coarse_point_matching_uno.py`
- fine：`core/COG/model/oneref_predator_fine_point_matching_uno.py`

关键变量：

- `roc_query_head`
- `roc_reference_head`
- `gt_roc_query`
- `gt_roc_reference`
- `loss_roc_w`
- `loss_roc_beta`

### 3.5 论文式表述建议

可以写成：

> We further introduce an ROC-coordinate supervision that explicitly regresses point representations into a geometry-consistent coordinate space for both the coarse and fine stages. This auxiliary objective goes beyond pairwise similarity learning by endowing each point feature with coordinate-level geometric semantics, leading to more stable and pose-aware correspondence estimation.

---

## 可直接写进论文的三点贡献版本

如果要写成 contribution list，可以整理成：

1. **A cross-view DINOv3 encoder** that performs bidirectional token interaction between query and reference images before point matching, producing view-aware dense descriptors for pose-free correspondence estimation.

2. **A structure-preserving regularization** that constrains the post-attention patch representations to preserve the intra-view similarity structure of the original DINO features, preventing cross-view interaction from destroying the semantic geometry of each individual view.

3. **An ROC-coordinate supervision scheme** applied to both coarse and fine matching stages, which explicitly regresses point features into a geometry-consistent coordinate space and strengthens pose-aware correspondence learning.

---

## 更适合摘要/方法段的整合表述

可以进一步合成一段：

> Our method builds on a cross-view DINOv3 encoder that injects explicit bidirectional interaction between the query and reference images at the token level. To stabilize such cross-view adaptation, we introduce a structure-preserving regularization that preserves the intra-view similarity structure of the original DINO representations after cross-attention. Finally, we augment both coarse and fine correspondence learning with an ROC-coordinate supervision, which explicitly maps point features into a geometry-consistent coordinate space. Together, these three components improve the discriminability, structural stability, and geometric faithfulness of pose-free reference matching.

---

## 备注

这份草稿是**严格按当前代码实现**整理的，因此：

- 第二点已经按你说的，明确基于 `compute_stego_structure_loss(...)`；
- 第三点明确写成 coarse 和 fine 两阶段共享的 ROC supervision；
- 若你后面希望把术语再论文化一些，我建议：
  - 把 “ROC” 的全称在论文中单独定义；
  - 把 “pose-free reference matching” 作为总任务表述；
  - 再把这三点分别放进 `Method` 和 `Contributions` 两个位置中。
