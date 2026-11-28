---
layout: post
title: "Diffusion → Flow Matching → DMD"
description: "从噪声预测、速度场到分布匹配蒸馏，理解生成路径与少步生成之间的联系。"
date: 2026-11-24 00:00:00 +0800
lang: zh-CN
permalink: /blog/diffusion-flow-matching-dmd/
categories: [生成模型]
tags: [Diffusion, Flow Matching, DMD, 最优传输]
math: true
mermaid: true
toc: true
---

## 1. 生成模型的本质：概率分布之间的映射

理解生成模型，可以从一个基本问题出发：如何将一个已知的、容易采样的概率分布，转换为一个复杂的目标数据分布？

以图像生成为例，假设存在两个分布：

- $p_{\mathrm{noise}}$：标准高斯噪声分布。
- $p_{\mathrm{data}}$：自然图像的数据分布。

生成模型希望学习一个映射 $G_\theta$，使得：

$$
z\sim p_{\mathrm{noise}},\quad x=G_\theta(z)
$$

生成样本所对应的概率分布满足：

$$
p_\theta\approx p_{\mathrm{data}}
$$

使用 Pushforward（推前测度）可以将这个目标表示为：

$$
(G_\theta)_\#p_{\mathrm{noise}}
\approx p_{\mathrm{data}}
$$

围绕这个目标，可以从四个角度理解扩散及流式生成模型的发展：

1. **Prediction Target**：神经网络需要学习什么？
2. **Probability Path**：两个概率分布之间如何演化？
3. **Numerical Solver**：如何高效求解生成轨迹？
4. **Distribution Matching**：如何衡量并优化生成分布与目标分布之间的差异？

从 Diffusion Model 到 Flow Matching，再到 Distribution Matching Distillation（DMD），都可以纳入这个分析框架。

### 1.1 样本、概率密度与生成映射

一张分辨率为 $H\times W$ 的 RGB 图像可以表示为 $\mathbb R^{3HW}$ 中的一个向量。生成一张图像意味着在这个空间中产生一个点；生成大量图像意味着从某个概率分布中采样。因此，单个样本的质量与整体分布的质量是两个需要同时考虑的问题。

即使知道生成函数 $G_\theta$，也未必能够直接计算 $p_\theta(x)$。对可逆且足够光滑的映射，变量替换公式先找到生成样本 $x$ 对应的噪声 $z=G_\theta^{-1}(x)$，再用逆映射的 Jacobian 行列式绝对值修正 $p_{\mathrm{noise}}(z)$，得到 $p_\theta(x)$。如果映射不可逆，或者其 Jacobian 行列式难以计算，就无法简单地使用变量替换公式获得概率密度。这类能够生成样本但通常无法直接计算密度的模型称为 Implicit Generative Model。

当映射由连续速度场定义，并且满足可逆性等条件时，可以得到 Continuous Normalizing Flow（CNF）。设 $\Phi_t$ 是 ODE 定义的流映射，则

$$
x_t=\Phi_t(z),\qquad p_t=(\Phi_t)_\#p_{\mathrm{noise}}.
$$

因此，生成模型既可以学习直接生成样本的映射，也可以学习产生该映射的连续动力系统。

### 1.2 时间记号

Diffusion 和 DMD 的 $t$ 表示加噪进度，Flow Matching 的 $t$ 表示生成进度。训练迭代次数记为 $k$。

---

## 2. Diffusion Model：从噪声预测到概率分布生成

### 2.1 噪声预测的训练目标

以 DDPM（Denoising Diffusion Probabilistic Models）为例，首先需要确定神经网络的输入、输出以及监督目标。

假设原始数据为：

$$
x_0\sim p_{\mathrm{data}}
$$

从标准高斯分布中采样噪声：

$$
\epsilon\sim\mathcal N(0,I)
$$

定义前向扩散过程：

$$
x_t=\sqrt{\bar\alpha_t}x_0+
\sqrt{1-\bar\alpha_t}\epsilon
$$

随着时间步 $t$ 增大，原始数据的信息逐渐减少，噪声成分逐渐增加，最终使数据分布近似标准高斯分布。

这个公式可以从 $x_0$ 直接得到任意时间步的 $x_t$，训练时无需逐步加噪。反向生成也可以跳过部分时间点，但需要使用 DDIM 等跨步采样方法；标准 DDPM 的相邻步公式不能直接用于跨步。

由于添加的噪声 $\epsilon$ 是已知的，因此可以直接将其作为神经网络的监督目标。

| 项目 | 定义 |
|---|---|
| Input | $x_t,t$ |
| Output | $\epsilon_\theta(x_t,t)$ |
| Target | $\epsilon$ |
| Loss | MSE |

训练目标为：

$$
\mathcal L_{\mathrm{diffusion}}
=
\mathbb E_{x_0,t,\epsilon}
\left[
\|\epsilon_\theta(x_t,t)-\epsilon\|^2
\right]
$$

从训练形式上看，这是一个监督回归问题。由于监督信号可以通过原始数据和随机噪声自动构造，因此也可以归入自监督学习。

### 2.2 噪声预测与 Score Function

为什么学习噪声就能够生成图像？

其核心在于噪声预测与 Score Function 之间的数学关系。

定义：

$$
x_t=\alpha_tx_0+\sigma_t\epsilon
$$

Score Function 为：

$$
s(x_t,t)=\nabla_{x_t}\log p_t(x_t)
$$

在最优噪声预测条件下，两者满足：

$$
s(x_t,t)
=
-\frac{\mathbb E[\epsilon\mid x_t,t]}{\sigma_t}
$$

因此，训练完成的噪声预测网络可以用于估计 Score：

$$
s_\theta(x_t,t)
=
-\frac{\epsilon_\theta(x_t,t)}{\sigma_t}
$$

Score 描述了当前位置的对数概率密度在空间中的变化方向。

从几何角度理解，图像可以看作高维空间中的一个点，自然图像形成某种复杂的概率分布。神经网络学习到的 Score，为生成过程提供了与该概率分布相关的方向信息。

结合扩散动力学，就可以从高斯噪声出发，通过不断更新样本的位置，最终生成符合目标分布的图像。

### 2.3 MSE 的最优预测与条件期望

给定 $x_t$ 和 $t$，原始样本与添加的噪声通常无法唯一确定。设任意预测函数为 $h$，条件平方误差可以分解为：

$$
\begin{aligned}
\mathbb E[\|h(x_t,t)-\epsilon\|^2\mid x_t,t]
={}&\|h(x_t,t)-\mathbb E[\epsilon\mid x_t,t]\|^2\\
&+\mathbb E[\|\epsilon-\mathbb E[\epsilon\mid x_t,t]\|^2\mid x_t,t].
\end{aligned}
$$

第二项与预测函数无关，因此 MSE 的最优解是

$$
\epsilon^*(x_t,t)=\mathbb E[\epsilon\mid x_t,t].
$$

这一结论同样适用于后面的 Flow Matching 和 Fake Score Model：通过已知的单样本监督信号，可以学习关于整个分布的条件期望。

进一步推导 Score。由于

$$
p_t(x)=\int p_t(x\mid y)p_{\mathrm{data}}(y)\,dy,
\qquad p_t(x\mid y)=\mathcal N(x;\alpha_ty,\sigma_t^2I),
$$

对 $x$ 求导，并使用 Bayes 公式：

$$
\begin{aligned}
\nabla_x\log p_t(x)
&=\frac{\int \nabla_xp_t(x\mid y)p_{\mathrm{data}}(y)\,dy}{p_t(x)}\\
&=\mathbb E[\nabla_x\log p_t(x\mid y)\mid x_t=x]\\
&=-\frac{x-\alpha_t\mathbb E[y\mid x_t=x]}{\sigma_t^2}\\
&=-\frac{\mathbb E[\epsilon\mid x_t=x]}{\sigma_t}.
\end{aligned}
$$

这解释了为什么可以使用已知噪声训练未知数据分布的 Score。网络无需获得 $p_t(x)$ 的数值，只需要学习其对数密度梯度。

当 $\alpha_t\ne0$ 时，还可以得到去噪预测的形式（Tweedie 公式的高斯噪声形式）：

$$
\widehat x_0(x_t,t)=\mathbb E[x_0\mid x_t]=\frac{x_t+\sigma_t^2s_t(x_t)}{\alpha_t}.
$$

### 2.4 Noise、Score、Data Prediction 与 v-Prediction

对于 $\alpha_t^2+\sigma_t^2=1$ 的 VP 扩散路径，常见的 v-Prediction 定义为 $v=\alpha_t\epsilon-\sigma_tx_0$，可以反解得到

$$
x_0=\alpha_tx_t-\sigma_tv,\qquad \epsilon=\sigma_tx_t+\alpha_tv.
$$

| 参数化 | 监督目标 | 网络输出的含义 |
|---|---|---|
| Noise Prediction | $\epsilon$ | 添加噪声的条件期望 |
| Data Prediction | $x_0$ | 原始数据的条件期望 |
| Score Prediction | $-\epsilon/\sigma_t$ | 加噪分布的对数密度梯度 |
| v-Prediction | $\alpha_t\epsilon-\sigma_tx_0$ | 数据与噪声线性组合的条件期望 |

这些参数化在相应条件下可以进行转换，但不同时间权重、网络误差和训练目标会影响有限容量模型的学习效果。扩散 v-Prediction 也需要与第 4 节的 ODE Velocity Field 区分：前者是特定的预测参数化，后者是 $dx_t/dt$。

### 2.5 DDPM 的反向采样更新

设 DDPM 每一步的噪声方差为 $\beta_t$，记 $a_t=1-\beta_t$、$\bar\alpha_t=\prod_{i=1}^t a_i$。标准噪声预测参数化下的反向均值为

$$
\mu_\theta(x_t,t)=\frac{1}{\sqrt{a_t}}\left(x_t-\frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\epsilon_\theta(x_t,t)\right).
$$

例如，使用固定后验方差 $\widetilde\beta_t=\frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}\beta_t$ 时，对于 $t>1$，采样公式为

$$
x_{t-1}=\mu_\theta(x_t,t)+\sqrt{\widetilde\beta_t}\,\xi_t,\qquad \xi_t\sim\mathcal N(0,I).
$$

最后一步通常使用反向均值。去噪涉及缩放当前样本、利用网络预测计算反向均值，以及在随机采样中添加适当的随机扰动。迭代中的噪声预测值需要根据当前状态重新计算。

---

## 3. 从 SDE 到 ODE：生成过程的连续时间建模

### 3.1 Stochastic Differential Equation

扩散过程可以使用随机微分方程（SDE）进行连续时间建模：

$$
dx=f(x,t)dt+g(t)dW_t
$$

其中：

- $f(x,t)$：Drift，描述确定性的变化趋势。
- $g(t)$：Diffusion Coefficient，控制随机扰动的幅度。
- $dW_t$：布朗运动的随机增量。

前向 SDE 将数据分布逐渐转换为噪声分布。

对应的反向 SDE 为：

$$
dx=
\left[
f(x,t)-g(t)^2\nabla_x\log p_t(x)
\right]dt
+g(t)d\bar W_t
$$

反向求解该方程，即可从噪声分布生成数据分布。这里沿用前向过程的时间坐标，采样时 $t$ 从终点向零递减。

这里的关键学习对象就是：

$$
\nabla_x\log p_t(x)
$$

这也是 Score-based Generative Model 的核心。

### 3.2 扩散模型的串行采样成本

传统扩散模型通常需要执行多次串行的神经网络前向计算。

假设一个采样器需要执行 $N$ 次神经网络计算，则推理成本可以近似表示为：

$$
C_{\mathrm{inference}}
\approx N\cdot C_{\mathrm{network}}
$$

这里的 $N$ 对应 NFE（Number of Function Evaluations）。

减少 NFE，是提高生成速度的重要途径。

需要区分训练与推理：扩散模型训练时通常可以直接采样任意时间步的 $x_t$，因此单次训练无需完整模拟全部扩散过程。

### 3.3 Probability Flow ODE

对于上述 SDE，可以构造对应的 Probability Flow ODE：

$$
\frac{dx}{dt}
=
f(x,t)
-\frac12g(t)^2\nabla_x\log p_t(x)
$$

在 Score 准确、方程满足相应条件的情况下，Probability Flow ODE 与对应的 SDE 具有相同的各时间边缘分布。

ODE 提供了一个确定性的生成过程，可以使用成熟的数值方法进行求解。

### 3.4 从 Fokker–Planck Equation 推导 Probability Flow ODE

SDE 对单个粒子的运动进行建模。相应的概率密度演化由 Fokker–Planck Equation（FPE）描述。当扩散系数 $g(t)$ 与空间位置无关时，有

$$
\partial_t p_t=-\nabla\cdot(f p_t)+\frac12g(t)^2\Delta p_t.
$$

利用 $\nabla p_t=p_t\nabla\log p_t$，将扩散项改写为散度形式：

$$
\partial_t p_t=-\nabla\cdot\left[p_t\left(f-\frac12g(t)^2\nabla\log p_t\right)\right].
$$

对于确定性 ODE $dx_t/dt=v_t(x_t)$，对应的密度演化方程为 $\partial_t p_t=-\nabla\cdot(p_tv_t)$。于是选择

$$
v_t=f-\frac12g(t)^2s_t
$$

就可以构造与原 SDE 具有相同边缘分布的 ODE。这里需要满足适当的正则条件及初始分布条件。两种动力系统的单样本轨迹可以不同；相同的是每个时间对应的概率分布。

### 3.5 数值求解误差与 NFE

设生成 ODE 为 $\dot x=v(x,t)$。Euler Method 只需要一次速度预测：

$$
x_{t+h}=x_t+h\,v(x_t,t).
$$

Heun Method 使用起点和预测终点的速度：

$$
\begin{aligned}
k_1&=v(x_t,t),\\
k_2&=v(x_t+hk_1,t+h),\\
x_{t+h}&=x_t+\frac h2(k_1+k_2).
\end{aligned}
$$

在充分平滑的条件下，Euler 的全局离散误差通常为 $O(\lvert h\rvert)$，Heun 为 $O(h^2)$。Heun 每一步通常需要两次网络计算，因此相同的采样步数可能对应不同的 NFE。生成速度还受到预测误差、数值求解器以及轨迹曲率影响。减少步数可以从两方面进行：提高每次函数计算的数值求解效率，或者训练具有更简单生成轨迹的模型。

### 3.6 代表性采样方法

| 方法 | 核心思想 |
|---|---|
| DDPM | 随机逐步去噪 |
| DDIM | 支持确定性采样及时间步跳跃 |
| Probability Flow ODE | 将生成过程表示为连续动力系统 |
| DPM-Solver | 利用扩散 ODE 的结构进行高阶数值求解 |

这些方法建立了一个重要的认识：**生成模型的推理效率，同时取决于所学习的动力系统以及求解该动力系统的方法。**

---

## 4. Flow Matching：直接学习分布传输的速度场

### 4.1 从 Score 到 Velocity Field

如果将生成模型理解为两个概率分布之间的传输，那么可以直接构造分布演化路径，并学习该路径对应的速度场。

这就是 Flow Matching 的基本思想。

为了方便讨论，本节重新定义时间方向：

- $t=0$：噪声分布。
- $t=1$：数据分布。

假设：

$$
z\sim p_{\mathrm{noise}},\quad
y\sim p_{\mathrm{data}}
$$

构造最简单的线性插值路径：

$$
x_t=(1-t)z+ty
$$

对时间求导：

$$
\frac{dx_t}{dt}=y-z
$$

于是，可以直接得到神经网络的监督目标。

| 项目 | 定义 |
|---|---|
| Input | $x_t,t$ |
| Output | $v_\theta(x_t,t)$ |
| Target | $y-z$ |
| Loss | MSE |

训练目标为：

$$
\mathcal L_{\mathrm{FM}}
=
\mathbb E_{z,y,t}
\left[
\|v_\theta(x_t,t)-(y-z)\|^2
\right]
$$

此时，神经网络学习的是 Velocity Field，即速度场。

### 4.2 从速度场到生成过程

训练完成后，从高斯噪声出发：

$$
x_0\sim\mathcal N(0,I)
$$

求解以下 ODE：

$$
\frac{dx_t}{dt}=v_\theta(x_t,t)
$$

使用 Euler Method 进行时间离散化：

$$
x_{t+\Delta t}
=
x_t+\Delta t\cdot v_\theta(x_t,t)
$$

不断累加速度与时间间隔的乘积，最终获得：

$$
x_1\sim p_\theta
$$

理想情况下：

$$
p_\theta=p_{\mathrm{data}}
$$

从概率分布的角度，速度场与概率密度之间满足 Continuity Equation（连续性方程）：

$$
\frac{\partial p_t(x)}{\partial t}
+
\nabla_x\cdot
\left(p_t(x)v_t(x)\right)
=0
$$

该方程描述了概率质量如何随着速度场在空间中移动。

因此，Flow Matching 可以理解为通过神经网络学习一个连续速度场，使概率质量从初始分布逐渐传输至目标分布。

### 4.3 线性插值与生成轨迹的曲率

对于单独一组噪声与数据样本，线性插值路径为：

$$
x_t=(1-t)z+ty
$$

其速度始终为：

$$
v_t=y-z
$$

然而，不同样本对构造的路径可能在同一时间、同一空间位置相交。

在这种情况下，神经网络通过 MSE 学习到的最优边缘速度场为：

$$
v^*(x,t)
=
\mathbb E[y-z\mid x_t=x]
$$

也就是说，网络学习的是给定当前位置和时间条件下的平均速度。

因此，即使所有条件插值路径均为直线，最终求解边缘速度场时，生成轨迹仍然可能具有曲率。

Rectified Flow 引入 Reflow，通过重新构造样本配对关系，使生成轨迹逐渐接近直线，从而提高少步数值求解的准确性。

### 4.4 Conditional Flow Matching 与边缘速度场的数学联系

记条件随机速度 $U=y-z$，边缘速度 $u_t(x)=\mathbb E[U\mid x_t=x]$。通过条件期望的性质，可以将训练目标分解为：

$$
\begin{aligned}
\mathcal L_{\mathrm{CFM}}(\theta)
&=\mathbb E\|v_\theta(x_t,t)-U\|^2\\
&=\mathbb E\|v_\theta(x_t,t)-u_t(x_t)\|^2\\
&\quad+\mathbb E\|U-u_t(x_t)\|^2.
\end{aligned}
$$

第二项与 $\theta$ 无关。因此直接回归条件速度与回归边缘速度具有相同的期望参数梯度。这是 Conditional Flow Matching 能够在不直接计算边缘分布的情况下训练连续生成模型的原因，参见文献 [5]。

还可以从弱形式推导连续性方程。设 $\varphi$ 为任意光滑紧支撑测试函数，则

$$
\begin{aligned}
\frac{d}{dt}\mathbb E[\varphi(x_t)]
&=\mathbb E[\nabla\varphi(x_t)^\top U]\\
&=\mathbb E[\nabla\varphi(x_t)^\top u_t(x_t)]\\
&=\int \nabla\varphi(x)^\top u_t(x)p_t(x)\,dx.
\end{aligned}
$$

分部积分后得到 $\partial_t p_t+\nabla\cdot(p_tu_t)=0$。因此，理想的边缘速度场能够驱动所设计的概率路径。

### 4.5 一个高斯分布例子：条件直线与边缘轨迹

考虑一维情形，噪声与数据独立，且两者均服从标准高斯分布：

$$
z,y\overset{\mathrm{iid}}{\sim}\mathcal N(0,1),\qquad x_t=(1-t)z+ty.
$$

由高斯分布的性质：

$$
p_t=\mathcal N(0,A_t),\qquad A_t=(1-t)^2+t^2.
$$

虽然起点与终点分布完全相同，中间时刻的方差却发生了变化。例如 $t=1/2$ 时方差为 $1/2$。条件期望给出的边缘速度为

$$
u_t(x)=\frac{2t-1}{A_t}x.
$$

求解 ODE 可得 $x_t=\sqrt{A_t}\,x_0$。因此，当初始样本 $x_0\ne0$ 时，它会在前半段向零移动，后半段返回初始位置。这条随时间变化的生成轨迹不具有恒定速度。独立配对在这里引入了额外的分布变化；恒等耦合 $y=z$ 可以直接给出静止的概率路径。生成路径的复杂程度与样本耦合关系有关。

### 4.6 Score 与 Velocity 的一般转换关系

Diffusion 与 Flow Matching 可以建立在同一类高斯概率路径上。设噪声 $z$ 与数据 $y$ 独立，并采用噪声到数据的时间方向：

$$
x_t=a(t)y+b(t)z.
$$

条件速度为 $\dot a(t)y+\dot b(t)z$，因此边缘速度为

$$
u_t(x)=\dot a(t)\mathbb E[y\mid x_t=x]+\dot b(t)\mathbb E[z\mid x_t=x].
$$

利用前文的 Score 恒等式，在 $a(t),b(t)>0$ 时，

$$
\mathbb E[z\mid x_t=x]=-b(t)s_t(x),\quad
\mathbb E[y\mid x_t=x]=\frac{x+b(t)^2s_t(x)}{a(t)}.
$$

代入即可得到

$$
u_t(x)=\frac{\dot a(t)}{a(t)}x+\left(\frac{\dot a(t)b(t)^2}{a(t)}-\dot b(t)b(t)\right)s_t(x).
$$

对于独立耦合的线性路径 $a(t)=t,\ b(t)=1-t$，特别有

$$
u_t(x)=\frac{x+(1-t)s_t(x)}{t},\qquad 0<t<1.
$$

这些关系说明 Score 和 Velocity 在给定概率路径后存在数学联系。最优传输耦合通常会改变噪声与数据之间的独立关系，上述高斯条件期望公式不能直接用于任意耦合。

### 4.7 Rectified Flow 与 Reflow 的作用

首先使用初始耦合训练速度场 $v^{(1)}$。采样噪声 $z$，求解已经训练的 ODE 得到终点 $\widehat y=\Phi_1^{(1)}(z)$，由此形成新的配对 $(z,\widehat y)$。再使用这些配对构造直线插值并训练新的速度场：

$$
\mathcal L_{\mathrm{reflow}}=\mathbb E\left[\left\|v^{(2)}((1-t)z+t\widehat y,t)-(\widehat y-z)\right\|^2\right].
$$

这个过程利用已学习的生成映射重新确定样本配对，目的是使后续生成轨迹更接近恒定速度的路径。其结果依赖模型能力、训练效果与求解误差。Reflow 本身也不要求重新得到全局最优传输耦合，参见文献 [6]。

---

## 5. Optimal Transport 与传输路径设计

Flow Matching 引出了一个自然的问题：初始噪声样本应该与哪个目标数据样本配对？

如果直接独立采样两个分布中的样本，则对应的耦合关系为：

$$
\pi(z,y)
=
p_{\mathrm{noise}}(z)p_{\mathrm{data}}(y)
$$

这种配对方式构造的路径可能存在较多交叉，增加边缘速度场的复杂程度。

Optimal Transport（最优传输，OT）则提供了一种基于传输代价选择耦合关系的方法。

### 5.1 Wasserstein Distance

对于两个具有有限二阶矩的概率分布 $p$ 和 $q$，二阶 Wasserstein 距离的平方为：

$$
W_2^2(p,q)
=
\inf_{\pi\in\Pi(p,q)}
\mathbb E_{(x,y)\sim\pi}
\left[\|x-y\|^2\right]
$$

其中：

- $\Pi(p,q)$ 表示所有以 $p$ 和 $q$ 为边缘分布的联合分布。
- $\pi$ 表示两个分布之间的传输耦合。
- $\lVert x-y\rVert^2$ 表示传输代价。

Optimal Transport 的目标是寻找整体传输代价最小的耦合关系。

### 5.2 OT-CFM

在 Conditional Flow Matching 中，可以使用最优传输耦合选择训练样本对：

$$
(z,y)\sim\pi_{\mathrm{OT}}
$$

随后构造：

$$
x_t=(1-t)z+ty
$$

训练速度场：

$$
\mathcal L_{\mathrm{OT-CFM}}
=
\mathbb E_{\pi_{\mathrm{OT}},t}
\left[
\|v_\theta(x_t,t)-(y-z)\|^2
\right]
$$

更合理的样本配对关系有助于简化速度场、降低轨迹曲率，并改善少步采样的效率。

在适当的数学条件下，二次代价对应的最优传输插值还可以形成 Wasserstein 空间中的测地线。训练中常用小批次样本求解 OT，得到的是批次内的最优配对。

这里体现了 OT 在生成建模中的第一个作用：

**通过设计初始分布与目标分布之间的传输耦合，改善生成路径的几何性质。**

### 5.3 静态最优传输与动态最优传输

Kantorovich 形式允许使用联合分布 $\pi$ 描述传输关系。若最优耦合可以由映射 $T$ 表示，则对应 Monge 形式：

$$
\inf_{T:\ T_\#p=q}\mathbb E_{x\sim p}\|T(x)-x\|^2.
$$

对于二次传输代价，Benamou–Brenier 公式还提供了动态形式：

$$
W_2^2(p,q)=\inf_{\rho_t,u_t}\int_0^1\int\rho_t(x)\|u_t(x)\|^2\,dx\,dt,
$$

其中约束为 $\partial_t\rho_t+\nabla\cdot(\rho_tu_t)=0$，$\rho_0=p,\ \rho_1=q$。静态形式研究如何分配概率质量，动态形式研究如何通过速度场以最小动能完成传输。这使 OT 与 Flow Matching 的连续性方程形成直接联系。Flow Matching 拟合指定概率路径对应的速度场；只有在该路径满足适当的最优传输条件时，才可以将它理解为上述动能最小化问题的解。

### 5.4 小批次 OT 的样本配对

假设噪声批次为 $\lbrace z_i\rbrace_{i=1}^n$，数据批次为 $\lbrace y_j\rbrace_{j=1}^m$，定义代价矩阵 $C_{ij}=\lVert z_i-y_j\rVert^2$。经验分布之间的 OT 问题为

$$
\min_{P\ge0}\sum_{i,j}P_{ij}C_{ij},\qquad
P\mathbf1_m=\frac1n\mathbf1_n,\quad P^\top\mathbf1_n=\frac1m\mathbf1_m.
$$

其中 $P_{ij}$ 表示从第 $i$ 个噪声样本向第 $j$ 个数据样本传输的质量。求得 $P$ 后，可以按其概率采样训练配对，并构造 Flow Matching 的训练目标。

例如一维经验分布的两个噪声点为 $(-2,2)$，两个数据点为 $(-1,3)$，质量均为 $1/2$。配对 $-2\to-1,\ 2\to3$ 的平均二次代价为 $1$，配对 $-2\to3,\ 2\to-1$ 的代价为 $17$。OT 会选择代价为 $1$ 的配对。

小批次 OT 使训练无需预先求解整个数据分布之间的全局耦合，但批次内最优配对只能近似总体最优传输。图像或 latent 空间中的欧氏距离也未必能够准确表示语义相似性。

---

## 6. Distribution Matching Distillation：从多步生成到少步生成

扩散模型和 Flow Matching 模型在生成时通常都需要多次神经网络计算。DMD 研究的是如何将已有的多步教师模型蒸馏为少步学生模型；原始 DMD 使用扩散教师，后续工作也将这类方法用于流式生成模型，参见文献 [8,10]。

假设已有一个训练完成的教师模型，以 $p_{\mathrm{real}}$ 表示教师 Score 所近似描述的目标分布。

构造一个学生生成器：

$$
x=G_\theta(z),\quad
z\sim\mathcal N(0,I)
$$

希望学生生成器通过一次或少数几次神经网络计算，产生与目标分布接近的样本。

### 6.1 从样本级蒸馏到分布级蒸馏

一种常见的蒸馏方式是使用相同的初始噪声，分别获得教师和学生的输出，并最小化两者之间的差异：

$$
\mathcal L_{\mathrm{reg}}
=
\mathbb E_z
\left[
\|G_\theta(z)-G_{\mathrm{teacher}}(z)\|^2
\right]
$$

这种方式会约束学生与教师在同一个噪声输入下的输出关系。

从概率分布生成的角度，也可以直接优化：

$$
p_\theta\approx p_{\mathrm{real}}
$$

只要学生生成的整体分布能够匹配目标分布，就可以允许学生采用不同的噪声到数据映射。

这就是 Distribution Matching Distillation（DMD）的核心思想。

---

## 7. DMD 的数学原理：Reverse KL 与 Score Difference

### 7.1 Reverse KL 作为分布匹配目标

先在学生分布和目标分布都有光滑密度的理想情形下，用 Reverse KL Divergence 解释 Score Difference。DMD 在训练时会对多个噪声水平估计 Score Difference，第 7.4 节再给出加噪后的分布目标：

$$
D_{\mathrm{KL}}
(p_\theta\|p_{\mathrm{real}})
=
\mathbb E_{x\sim p_\theta}
\left[
\log p_\theta(x)
-\log p_{\mathrm{real}}(x)
\right]
$$

其中，学生生成器定义了隐式概率分布：

$$
p_\theta=(G_\theta)_\#p_{\mathrm{noise}}
$$

虽然可以直接从学生生成器获得样本，但是通常无法直接计算该分布的概率密度。

DMD 的关键在于，可以将 KL 散度对生成器参数的梯度转换为两个 Score Function 的差值。

定义：

$$
s_{\mathrm{real}}(x)
=
\nabla_x\log p_{\mathrm{real}}(x)
$$

$$
s_{\mathrm{fake}}(x)
=
\nabla_x\log p_\theta(x)
$$

在满足相应正则条件时，可以得到：

$$
\nabla_\theta D_{\mathrm{KL}}
=
\mathbb E_z
\left[
J_{G_\theta}^{\mathsf T}
\left(
s_{\mathrm{fake}}(x)
-s_{\mathrm{real}}(x)
\right)
\right]
$$

其中：

$$
J_{G_\theta}
=
\frac{\partial G_\theta(z)}{\partial\theta}
$$

这意味着，只要能够估计教师分布和学生分布的 Score，就可以构造学生生成器的参数更新梯度。

#### 从 KL 散度推导 Score Difference

令 $q=p_{\mathrm{real}}$，假设学生分布具有光滑概率密度，且可以交换求导与积分。通过重参数化 $x_\theta=G_\theta(z)$，可写出：

$$
\mathcal F(\theta)=\mathbb E_z[\log p_\theta(x_\theta)-\log q(x_\theta)].
$$

这里的 $\log p_\theta(x_\theta)$ 对 $\theta$ 有两种依赖：概率密度函数本身随参数改变，其计算位置 $x_\theta$ 也随参数改变。使用 Chain Rule：

$$
\begin{aligned}
\nabla_\theta\mathcal F
={}&\mathbb E_z[\left.\nabla_\theta\log p_\theta(x)\right|_{x=x_\theta}]\\
&+\mathbb E_z[J_\theta(z)^\top(s_{\mathrm{fake}}(x_\theta)-s_{\mathrm{real}}(x_\theta))].
\end{aligned}
$$

第一项满足

$$
\begin{aligned}
\mathbb E_{x\sim p_\theta}[\nabla_\theta\log p_\theta(x)]
&=\int\nabla_\theta p_\theta(x)\,dx\\
&=\nabla_\theta\int p_\theta(x)\,dx=0.
\end{aligned}
$$

因此只剩下 Score Difference 经过生成器 Jacobian 映射得到的参数梯度。这个推导需要概率密度和相应的正则条件；若未加噪的生成分布为奇异测度，可先在具有光滑密度的加噪分布上建立目标。

### 7.2 DMD 的三个模型及其职责

DMD 包含三个核心模型。

**Student Generator**

$$
x=G_\theta(z)
$$

负责生成样本，也是蒸馏完成后用于推理的模型。

**Real Score Model**

$$
s_{\mathrm{real}}(x_t,t)
$$

通常由预训练的教师扩散模型提供，用于估计目标分布的 Score，训练过程中保持参数固定。

**Fake Score Model**

$$
s_{\mathrm{fake}}(x_t,t)
$$

用于估计当前学生生成分布的 Score。

由于学生生成器的参数不断更新，其对应的概率分布也在不断变化。因此，Fake Score Model 需要持续使用学生生成的样本进行训练。

可以将这三个模型理解为学生、教授和助教：

- 学生负责生成样本。
- 教授提供目标分布的信息。
- 助教负责估计学生当前的分布。
- 教授与助教的 Score Difference 共同构成学生的优化方向。

#### Fake Score Model 的训练目标

设辅助扩散模型参数为 $\phi$，令 $x=G_\theta(z)$，对学生样本添加噪声 $x_t=\alpha_tx+\sigma_t\epsilon$。Fake Score Model 可以使用与普通扩散模型相同的 Noise Prediction Loss：

$$
\mathcal L_{\mathrm{fake}}(\phi)=\mathbb E_{z,t,\epsilon}\left[\|\epsilon_\phi(\alpha_t\operatorname{sg}(G_\theta(z))+\sigma_t\epsilon,t)-\epsilon\|^2\right].
$$

其中 $\operatorname{sg}$ 表示 Stop Gradient。训练辅助模型时保持学生生成器参数固定。根据第 2 节的推导，网络在理想条件下学习 $\mathbb E[\epsilon\mid x_t,t]$，因此

$$
s_{\mathrm{fake}}(x_t,t)\approx-\frac{\epsilon_\phi(x_t,t)}{\sigma_t}.
$$

学生生成器提供当前分布中的随机样本，Fake Score Model 通过大量这样的样本学习整个加噪分布的密度梯度。辅助模型是否能够及时反映学生分布的变化，会直接影响 DMD 梯度的准确性。

### 7.3 Fake Score 在 DMD 梯度中的作用

将 Reverse KL 展开：

$$
D_{\mathrm{KL}}
(p_\theta\|p_{\mathrm{real}})
=
-H(p_\theta)
-
\mathbb E_{p_\theta}
[\log p_{\mathrm{real}}(x)]
$$

其中：

$$
H(p_\theta)
=
-\mathbb E_{p_\theta}
[\log p_\theta(x)]
$$

表示学生分布的微分熵。

因此，Reverse KL 同时包含学生自身的熵相关项，以及目标分布的对数概率密度项。

如果只使用教师 Score 引导学生，生成样本可能不断向教师分布的高密度区域集中，从而损失多样性。

Fake Score 提供了学生自身的密度梯度信息。

对于生成样本，DMD 对应的更新引导方向可以表示为：

$$
\Delta x
\propto
s_{\mathrm{real}}(x)
-
s_{\mathrm{fake}}(x)
$$

其中，教师 Score 引导样本向目标分布移动，负的学生 Score 对学生自身的密度集中形成调节。

这使优化过程能够同时考虑教师分布与学生分布。

### 7.4 生成样本加噪的作用

在高维空间中，教师分布和学生分布可能缺乏充分的重叠区域，其概率密度及 Score 也可能难以直接估计。

因此，DMD 对学生生成样本添加随机噪声：

$$
x=G_\theta(z)
$$

$$
x_t=\alpha_tx+\sigma_t\epsilon
$$

分别定义添加噪声后的教师分布与学生分布：

$$
p_{\mathrm{real},t},
\qquad
p_{\theta,t}
$$

考虑跨噪声水平的分布匹配目标：

$$
\mathcal L_{\mathrm{IKL}}
=
\int
w(t)
D_{\mathrm{KL}}
(p_{\theta,t}\|p_{\mathrm{real},t})
\,dt
$$

当权重仅依赖时间时，可以得到相应的分布匹配梯度。DMD 在此基础上使用估计的 Score 和梯度归一化策略，构造近似梯度：

$$
\nabla_\theta\mathcal L_{\mathrm{DMD}}
\approx
\mathbb E_{z,t,\epsilon}
\left[
w_t\alpha_t
J_{G_\theta}^{\mathsf T}
\left(
s_{\mathrm{fake}}(x_t,t)
-
s_{\mathrm{real}}(x_t,t)
\right)
\right]
$$

DMD 的原始方法还使用 Regression Loss 来辅助训练，后续的 DMD2 通过双时间尺度更新、GAN Loss 等方法改善分布匹配，并移除了对预生成配对数据集的依赖。

### 7.5 从 Integral KL 到生成器训练目标

令 $q_t$ 为目标分布经过与学生相同的噪声过程后得到的分布。假设 $t\sim r(t)$，$r(t)>0$，积分目标中的权重为确定性函数 $w(t)$。对于固定的 $t$，链式法则给出 $\partial x_t/\partial\theta=\alpha_tJ_\theta(z)$。因此理想的梯度为

$$
\nabla_\theta\mathcal L_{\mathrm{IKL}}=
\mathbb E_{z,t\sim r,\epsilon}\left[\frac{w(t)}{r(t)}\alpha_tJ_\theta(z)^\top(s_{\mathrm{fake}}(x_t,t)-s_{\mathrm{real}}(x_t,t))\right].
$$

如果两个 Score Model 都使用噪声预测，则

$$
s_{\mathrm{fake}}-s_{\mathrm{real}}=\frac{\epsilon_{\mathrm{real}}-\epsilon_{\mathrm{fake}}}{\sigma_t}.
$$

如果两个模型都使用去噪数据预测，则

$$
s_{\mathrm{fake}}-s_{\mathrm{real}}=\frac{\alpha_t}{\sigma_t^2}(\widehat x_{0,\mathrm{fake}}-\widehat x_{0,\mathrm{real}}).
$$

可以看到，不同预测参数化最终都能转换为 Score Difference。原始 DMD 使用估计的 Score、噪声时间采样和依赖样本的归一化等策略；当权重依赖样本时，其梯度一般不能直接视为上述固定权重 Integral KL 的精确梯度，参见文献 [8]。

#### Flow Matching 的速度差与 Score 差

沿用第 4.6 节从噪声到数据的时间 $t$。目标分布和学生分布都采用线性插值 $x_t=(1-t)\epsilon+ty$，其中标准高斯噪声 $\epsilon$ 与各自的干净样本 $y$ 独立。固定 $0<t<1$，在同一位置 $x_t$，两个分布的边缘速度 $u$ 和 Score $s$ 都满足 $t\,u=x_t+(1-t)s$。两式相减，公共项 $x_t$ 抵消，于是

$$
s_{\mathrm{fake}}-s_{\mathrm{real}}
=\frac{t}{1-t}\bigl(u_{\mathrm{fake}}-u_{\mathrm{real}}\bigr).
$$

训练时，把同一个加噪学生样本交给辅助模型和教师模型，用辅助模型的速度预测减去教师模型的速度预测，再乘以 $t/(1-t)$，就能估计生成器梯度中的 Score 差。若用噪声系数 $t_{\mathrm{noise}}$ 表示这条线性路径的加噪进度，上式的生成时间取 $t=1-t_{\mathrm{noise}}$。

#### 代理损失与梯度传递

回到本节开头的加噪时间 $t$，单个样本的梯度估计为

$$
d(x,t,\epsilon)=\frac{w(t)}{r(t)}\alpha_t(s_{\mathrm{fake}}(x_t,t)-s_{\mathrm{real}}(x_t,t)).
$$

希望生成器收到 $J_\theta(z)^\top d$。一种等价的局部代理损失为

$$
\mathcal L_{\mathrm{proxy}}=\frac12\left\|x-\operatorname{sg}(x-d)\right\|^2.
$$

在当前计算位置，$\nabla_x\mathcal L_{\mathrm{proxy}}=d$，继而通过生成器进行反向传播。这个损失的数值一般不能作为 KL 散度的估计，其作用是向生成器传递指定梯度。Stop Gradient 也避免在更新生成器时对两个 Score Model 继续求输入 Jacobian，或者更新它们的参数。

### 7.6 DMD 的训练信息流

```mermaid
flowchart TD
    Z[随机噪声 z] --> G[Student Generator]
    G --> X[生成样本 x]
    X --> XT[添加随机噪声得到 x_t]
    XT --> R[Real Score Model]
    XT --> F[Fake Score Model]
    R --> D[Score Difference]
    F --> D
    D --> U[生成器参数梯度]
    U --> G
    X --> S[Stop Gradient]
    S --> L[辅助扩散模型的去噪损失]
    L --> F
```

训练中交替进行两种参数更新。更新 $\phi$ 时，使用当前学生生成样本学习 Fake Score，并保持生成器参数固定。更新 $\theta$ 时，通过教师和辅助模型估计 Score Difference，再将其传递给生成器，同时保持两个 Score Model 参数固定。

蒸馏完成后，推理通常只需要 Student Generator。Real Score Model 和 Fake Score Model 属于训练阶段的分布优化机制。

### 7.7 DMD2 的双时间尺度更新

Fake Score Model 估计的是随训练不断变化的学生分布。假设第 $k$ 次迭代的学生分布为 $p_{\theta_k}$，但辅助模型仍然接近过去的 $p_{\theta_{k-1}}$。此时 Score Difference 中混入了分布估计误差，可能给生成器带来错误的优化方向。

DMD2 针对这一问题采用 Two Time-Scale Update Rule，让 Fake Score Model 相对于生成器执行更多的更新，从而更准确地估计当前学生分布。此外，DMD2 引入使用真实图像的 GAN Loss，以补充教师 Score 估计的不足；对于多步学生，还通过模拟推理时的中间输入改善训练与推理之间的输入分布差异。原始 DMD 依赖的配对 Regression Loss 在 DMD2 中被移除，参见文献 [9]。

原始 DMD 的分布匹配机制、辅助模型的估计误差，以及 DMD2 的稳定性改进，共同说明分布目标的理论性质与训练中梯度估计的准确性都需要考虑。

---

## 8. Reverse KL 的局限性与 Optimal Transport 的引入

DMD 通过 Score Difference 建立了有效的分布匹配机制。

然而，Reverse KL 仍然存在一些值得研究的问题。

### 8.1 Mode Seeking

假设教师分布包含多个概率密度较高的区域，每个区域对应一种数据模式（Mode）。

当学生模型表达能力有限或训练未能充分收敛时，Reverse KL 可能使学生集中覆盖教师分布中的部分模式。

这种现象称为 Mode Seeking，并可能进一步导致 Mode Dropping 或 Mode Collapse。

对于图像生成任务，这意味着生成的单张图片可能具有较高质量，但大量生成样本之间缺乏足够的多样性。

### 8.2 低密度区域中的 Score 可靠性

在某个噪声水平 $t$，若学生的加噪样本 $x_t$ 位于教师加噪分布的低密度区域：

$$
p_{\mathrm{real},t}(x_t)\approx 0
$$

教师 Score 模型在此类输入上的估计可能出现较大误差。低密度本身不保证估计出错，可靠性还取决于模型和训练数据。

虽然添加噪声可以改善分布重叠，但仍然无法保证所有区域都具有准确的引导方向。

### 8.3 KL 缺乏显式的空间传输代价

先比较两个未加噪的一维分布：

$$
p=\delta_0,\qquad q=\delta_a
$$

其中 $\delta_a$ 表示位于 $a$ 的 Dirac Measure。

只要 $a\ne0$，两个分布的 KL 散度就是无穷大。

然而，它们之间的 Wasserstein 距离为：

$$
W_2(p,q)=|a|
$$

Wasserstein 距离能够描述两个分布之间的空间距离，即使两个分布的支持集完全分离，也可以建立具有明确几何意义的传输代价。

这个例子说明传输代价能够表达空间距离。DMD 比较的是加噪分布，下一节给出对应计算。

### 8.4 KL 与 Wasserstein 距离的具体计算

考虑两个具有相同方差的高斯分布：

$$
p=\mathcal N(\mu_p,\sigma^2),\qquad q=\mathcal N(\mu_q,\sigma^2).
$$

此时可以直接计算

$$
D_{\mathrm{KL}}(p\|q)=\frac{(\mu_p-\mu_q)^2}{2\sigma^2},\qquad W_2^2(p,q)=(\mu_p-\mu_q)^2.
$$

固定两者的均值差并令 $\sigma\to0$，KL 散度趋于无穷，Wasserstein 距离保持不变。这说明 KL 衡量的是相对概率密度，Wasserstein 距离衡量的是特定代价下的空间传输。

对于 DMD，还需要考虑加噪的影响。若分别对原分布采用 $x_t=\alpha_tx+\sigma_t\epsilon$，两者的加噪方差均为 $\alpha_t^2\sigma^2+\sigma_t^2$，均值差为 $\alpha_t(\mu_p-\mu_q)$。因此加噪后的 KL 为

$$
D_{\mathrm{KL}}(p_t\|q_t)=\frac{\alpha_t^2(\mu_p-\mu_q)^2}{2(\alpha_t^2\sigma^2+\sigma_t^2)}.
$$

适当添加噪声能够缓解支持集分离的问题，但当信号系数 $\alpha_t$ 很小、噪声占主导时，两个分布的差异也会变得难以辨认。这说明噪声时间的采样与权重设计会影响分布匹配的有效性。

---

## 9. 从 Wasserstein Gradient Flow 重新理解 DMD

为了进一步理解 DMD 与 OT 的关系，可以引入 Wasserstein Gradient Flow。

对于一个定义在概率分布空间上的能量泛函：

$$
\mathcal F[p]
=
D_{\mathrm{KL}}(p\|q)
$$

其变分导数为：

$$
\frac{\delta\mathcal F}{\delta p}
=
\log p-\log q+1
$$

在 Wasserstein 空间中，对应的梯度下降速度场为：

$$
u(x)
=
-\nabla_x
\frac{\delta\mathcal F}{\delta p}
$$

代入后得到：

$$
u(x)
=
\nabla_x\log q(x)
-
\nabla_x\log p(x)
$$

如果令 $q$ 为教师分布，$p$ 为学生分布，则有：

$$
u(x)
=
s_{\mathrm{real}}(x)
-
s_{\mathrm{fake}}(x)
$$

这与 DMD 使用的样本更新引导方向具有相同的数学形式。

对应的概率分布演化方程为：

$$
\frac{\partial p_\tau}{\partial\tau}
=
\nabla_x\cdot
\left(
p_\tau
\nabla_x\log\frac{p_\tau}{q}
\right)
$$

这里的 $\tau$ 表示分布优化时间，与扩散模型中的噪声时间 $t$ 具有不同含义。

这一关系提供了一个重要的理论视角：DMD 的 Score Difference 可以从概率分布空间中的梯度流进行理解。

不过，DMD 通过神经网络参数更新间接改变生成分布，参数空间中的梯度下降通常无法直接等同于精确的 Wasserstein Gradient Flow。

### 9.1 分布空间中的 Wasserstein 梯度下降

在 Euclidean Space 中，梯度下降寻找单位距离内使函数下降最快的方向。在 Wasserstein 空间中，需要通过概率质量的移动来定义距离和变化速度。

设概率密度 $p_\tau$ 沿速度场 $u$ 演化，满足 $\partial_\tau p_\tau=-\nabla\cdot(p_\tau u)$。对于能量泛函 $\mathcal F[p]$，使用变分导数和分部积分：

$$
\begin{aligned}
\frac{d}{d\tau}\mathcal F[p_\tau]
&=\int\frac{\delta\mathcal F}{\delta p}\partial_\tau p_\tau\,dx\\
&=\int p_\tau\left\langle\nabla\frac{\delta\mathcal F}{\delta p},u\right\rangle dx.
\end{aligned}
$$

在 Wasserstein 几何中，速度场的平方范数为 $\int p_\tau\lVert u\rVert^2\,dx$。因此梯度下降方向可以通过以下最小化问题得到：

$$
\min_u\int p_\tau\left(\left\langle\nabla\frac{\delta\mathcal F}{\delta p},u\right\rangle+\frac12\|u\|^2\right)dx.
$$

解为 $u=-\nabla(\delta\mathcal F/\delta p)$。于是有能量耗散关系：

$$
\frac{d}{d\tau}\mathcal F[p_\tau]=-\int p_\tau\left\|\nabla\frac{\delta\mathcal F}{\delta p}\right\|^2dx\le0.
$$

对于 KL 能量，该公式成为

$$
\frac{d}{d\tau}D_{\mathrm{KL}}(p_\tau\|q)=-\mathbb E_{p_\tau}\|s_{p_\tau}-s_q\|^2.
$$

右侧是负的 Relative Fisher Information。在满足正则条件时，Score Difference 描述了 KL 能量在 Wasserstein 几何中下降的方向和局部下降速率。

### 9.2 KL Gradient Flow 与 Langevin Dynamics

将 $q(x)=Z^{-1}\exp(-V(x))$ 写为由势能 $V$ 定义的目标分布，则 KL Gradient Flow 的连续性方程可以改写为

$$
\partial_\tau p_\tau=\Delta p_\tau+\nabla\cdot(p_\tau\nabla V).
$$

这同时也是 Langevin SDE

$$
dX_\tau=-\nabla V(X_\tau)d\tau+\sqrt2\,dW_\tau
$$

对应的 Fokker–Planck Equation。它具有由目标势能引起的漂移项，以及由熵引起的扩散项。在适当条件下，目标分布 $q$ 是稳定分布。这个联系来自 Wasserstein Gradient Flow 的经典理论，参见文献 [11]。

需要区分这里的优化时间 $\tau$ 与扩散模型的噪声时间 $t$。前者描述学生分布向固定目标分布演化，后者用于定义加噪分布或生成路径。

### 9.3 从单个 KL 推广到 Integral KL

前面讨论的 KL Gradient Flow 直接作用于未加噪分布。DMD 的理想目标还包含多个噪声水平。记 $P_t$ 为将分布 $p$ 转换为 $p_t$ 的加噪算子：

$$
x\sim p,\quad x_t=\alpha_tx+\sigma_t\epsilon,\quad p_t=P_tp.
$$

定义其伴随算子对函数的作用：

$$
(P_t^*h)(x)=\mathbb E_\epsilon[h(\alpha_tx+\sigma_t\epsilon)].
$$

对于固定权重 $w(t)$ 的泛函

$$
\mathcal F[p]=\int w(t)D_{\mathrm{KL}}(P_tp\|q_t)\,dt,
$$

变分导数为

$$
\frac{\delta\mathcal F}{\delta p}(x)=\int w(t)P_t^*\left(\log\frac{p_t}{q_t}+1\right)(x)\,dt.
$$

对 $x$ 求梯度，便得到其 Wasserstein 梯度下降速度：

$$
\boxed{u_p(x)=\int w(t)\alpha_t\,\mathbb E_\epsilon[s_{q_t}(x_t)-s_{p_t}(x_t)]\,dt.}
$$

这与第 7 节理想 DMD 梯度中的样本引导信号一致。区别在于这里对不同噪声水平和随机噪声求期望，定义了作用在未加噪样本位置上的连续速度场。训练中的 DMD 使用有限样本进行 Monte Carlo 估计，并使用两个网络近似 Score。

### 9.4 参数梯度下降与 Wasserstein Gradient Flow 的差异

设 $u_p(x)$ 是上述泛函在 Wasserstein 空间中的理想下降速度。若直接更新样本位置，可以写为

$$
x^{(i)}\leftarrow x^{(i)}+\eta u_p(x^{(i)}).
$$

每个样本由自身位置处的速度场决定移动方向。对于连续分布，这一步对应近似推前映射：

$$
p\mapsto(\operatorname{Id}+\eta u_p)_\#p.
$$

然而，DMD 的所有生成样本共享同一组神经网络参数。设

$$
x=G_\theta(z),\qquad J_\theta(z)=\frac{\partial G_\theta(z)}{\partial\theta}\in\mathbb R^{d\times m},
$$

其中 $d$ 是样本维数，$m$ 是参数数量。使用理想目标和普通参数梯度下降，连续训练动力学为

$$
\frac{d\theta}{d\tau}=\mathbb E_{z'}[J_\theta(z')^\top u_p(G_\theta(z'))].
$$

固定一个初始噪声 $z$，其生成结果随训练变化的速度为

$$
\begin{aligned}
\frac{dG_\theta(z)}{d\tau}
&=J_\theta(z)\frac{d\theta}{d\tau}\\
&=\mathbb E_{z'}[J_\theta(z)J_\theta(z')^\top u_p(G_\theta(z'))].
\end{aligned}
$$

定义生成器的 Jacobian Kernel：

$$
K_\theta(z,z')=J_\theta(z)J_\theta(z')^\top.
$$

则生成样本随参数训练产生的速度为

$$
\boxed{\frac{dx}{d\tau}=\mathbb E_{z'}[K_\theta(z,z')u_p(G_\theta(z'))].}
$$

这是一个由神经网络参数化决定的矩阵值核。某个样本的移动不仅受到自身的理想速度影响，还会受到其他样本的速度和共享参数关系影响。一般情况下，右侧不等于 $u_p(x)$。

如果生成映射存在多个噪声对应同一个 $x$，那么样本空间中的边缘速度还需要对条件 $G_\theta(z)=x$ 求期望：

$$
\widetilde u_p(x)=\mathbb E\left[\left.\frac{dG_\theta(z)}{d\tau}\right|G_\theta(z)=x\right].
$$

生成器分布因此满足 $\partial_\tau p=-\nabla\cdot(p\widetilde u_p)$。只有当该速度场产生与理想 Wasserstein 速度场相同的概率通量散度时，二者才对应相同的分布演化。

上述推导假设普通 Euclidean Gradient Descent、连续训练时间、精确梯度和适当的正则条件。Adam 等优化器会进一步改变参数更新规律。

### 9.5 高斯分布反例：参数更新停止，分布仍然可以继续优化

为了单独分析参数化的作用，考虑一个未加噪的单 KL 目标：

$$
q=\mathcal N(0,4),\qquad z\sim\mathcal N(0,1),\qquad G_\theta(z)=z+\theta.
$$

因此学生分布为 $p_\theta=\mathcal N(\theta,1)$。当 $\theta=0$ 时，两者均值相同，教师方差为 4，学生方差为 1。

两个分布的 Score 为

$$
s_q(x)=-\frac{x}{4},\qquad s_{p_\theta}(x)=-x.
$$

理想 Wasserstein 下降速度为

$$
u_p(x)=s_q(x)-s_p(x)=\frac34x.
$$

正半轴上的样本向右移动，负半轴上的样本向左移动，整体分布随之扩大方差。但生成器只有一个平移参数 $\theta$，无法改变方差。

由于 $J_\theta(z)=1$，其参数下降方向为

$$
\frac{d\theta}{d\tau}=\mathbb E_z[u_p(z)]=\frac34\mathbb E[z]=0.
$$

所以参数梯度已经为零，学生分布仍然不同于教师分布。这个例子说明生成器的表达能力可以限制 Wasserstein 空间中的优化方向。

### 9.6 即使能够表示目标分布，参数化仍然会改变演化速度

继续使用教师分布 $q=\mathcal N(0,4)$，允许生成器控制尺度 $a>0$：

$$
G_a(z)=az,\qquad p_a=\mathcal N(0,a^2).
$$

此时 KL 的闭式表达式为

$$
\mathcal F(a)=\frac12\left(\frac{a^2}{4}-1+\log\frac4{a^2}\right).
$$

普通梯度下降的连续时间形式为

$$
\frac{da}{d\tau}=\frac1a-\frac a4.
$$

由于该分布族在一维 Wasserstein-2 距离下满足 $W_2^2(p_a,p_{a^{\prime}})=(a-a^{\prime})^2$，这恰好与 KL 的精确 Wasserstein Gradient Flow 中尺度的演化一致。

现在将同一个生成器重新参数化为 $G_b(z)=e^bz$，即 $a=e^b$。两个模型能够表示的概率分布完全相同。普通参数梯度下降却给出

$$
\frac{db}{d\tau}=-a\frac{d\mathcal F}{da},\qquad
\frac{da}{d\tau}=a^2\left(\frac1a-\frac a4\right).
$$

同样的概率分布、同样的 KL 目标、同样的初始尺度，只是改变参数坐标，分布演化速度就发生了变化。这表明，仅仅拥有足够的模型表达能力，并不能保证普通参数梯度下降等价于 Wasserstein Gradient Flow。

### 9.7 参数空间几何与 Natural Gradient

可以尝试将理想样本速度投影到生成器参数变化允许的方向。局部最小二乘问题为

$$
\min_{\dot\theta}\mathbb E_z\|J_\theta(z)\dot\theta-u_p(G_\theta(z))\|^2.
$$

其正规方程为

$$
M_\theta\dot\theta=\mathbb E_z[J_\theta(z)^\top u_p(G_\theta(z))],\qquad M_\theta=\mathbb E_z[J_\theta(z)^\top J_\theta(z)].
$$

当矩阵可逆时，可以使用 $M_\theta^{-1}$ 对参数梯度进行预处理；矩阵奇异时，需要在可辨识的参数方向上求解。该方法对应生成映射空间中 $L^2$ 速度的投影。它在适当条件下可以改善对理想分布速度的近似，但并不自动等于概率分布空间的精确 Wasserstein Natural Gradient，因为同一个分布变化可能具有多种速度场和生成映射表示。

因此，从 Wasserstein Gradient Flow 推导 DMD 的优化信号是一件事，通过神经网络优化器执行该动力学又是一件事。两者的联系需要同时考虑能量泛函、生成器表达能力、参数化、梯度估计和优化器。

### 9.8 JKO Scheme：在分布空间中定义离散更新

Jordan–Kinderlehrer–Otto（JKO）方法提供了 Wasserstein Gradient Flow 的隐式时间离散化：

$$
p_{k+1}=\arg\min_p\left[\mathcal F[p]+\frac{1}{2h}W_2^2(p,p_k)\right].
$$

第一项要求新的分布具有更低能量，第二项限制一次更新移动的概率质量及距离。适当条件下，当时间步长 $h\to0$，该离散序列收敛到相应的 Wasserstein Gradient Flow。

注意，JKO 中的距离项 $W_2^2(p,p_k)$ 用于约束相邻优化迭代之间的变化；第 10 节的 OT 正则项 $W_2^2(p,q)$ 用于衡量学生与固定目标之间的差异。两者在目标函数中的作用不同。

---

## 10. 将 Optimal Transport 引入分布蒸馏

既然 Reverse KL 在模式覆盖和低密度区域存在局限性，那么可以考虑构造新的分布匹配目标：

$$
\mathcal F[p_\theta]
=
\mathcal L_{\mathrm{IKL}}
+
\lambda W_2^2
(p_\theta,p_{\mathrm{real}})
$$

其中：

- Integral KL 提供跨噪声水平的分布匹配信息。
- Wasserstein Distance 提供显式的几何传输信息。
- $\lambda$ 控制两种优化信号之间的权重。

在计算过程中，可以使用 Sinkhorn Algorithm 估计带有熵正则项的最优传输代价。

进一步定义 Sinkhorn Divergence：

$$
\begin{aligned}
S_\varepsilon(p,q)
={}&
\mathrm{OT}_\varepsilon(p,q)\\
&-\frac12\mathrm{OT}_\varepsilon(p,p)\\
&-\frac12\mathrm{OT}_\varepsilon(q,q)
\end{aligned}
$$

从而构造分布匹配目标：

$$
\mathcal L
=
\mathcal L_{\mathrm{IKL}}
+
\lambda S_\varepsilon
(p_\theta,p_{\mathrm{real}})
$$

2026 年 10 月发布的预印本 *sDMD: Sinkhorn Distribution Matching Distillation*，已经沿着这一方向展开研究，通过 Wasserstein Gradient Flow 解释 DMD，并引入自适应的 Sinkhorn 修正机制。

### 10.1 Entropic OT 与 Sinkhorn Algorithm

考虑两个经验分布 $p_B=\sum_i a_i\delta_{x_i}$ 和 $q_B=\sum_j b_j\delta_{y_j}$，其中权重非负且分别求和为 1。定义代价 $C_{ij}=c(x_i,y_j)$。一种带熵正则项的 OT 定义为

$$
\mathrm{OT}_\varepsilon(p_B,q_B)=\min_{P\in\Pi(a,b)}\left[\sum_{i,j}P_{ij}C_{ij}+\varepsilon D_{\mathrm{KL}}(P\|ab^\top)\right].
$$

这里的 $\varepsilon>0$ 是 OT 的正则化系数，与扩散模型中的随机噪声 $\epsilon$ 无关。定义 $K_{ij}=\exp(-C_{ij}/\varepsilon)$，最优传输矩阵具有形式 $P=\operatorname{diag}(u)K\operatorname{diag}(v)$。Sinkhorn 迭代交替更新

$$
u\leftarrow a\oslash(Kv),\qquad v\leftarrow b\oslash(K^\top u),
$$

其中 $\oslash$ 表示逐元素除法。该过程逐步满足传输矩阵的行和与列和约束。在数值计算中通常需要 Log-domain Sinkhorn 等稳定化方法，尤其当正则系数较小或者传输代价较大时。

熵正则使传输耦合通常更加平滑，但也可能导致 $\mathrm{OT}_\varepsilon(p,p)$ 非零。Sinkhorn Divergence 通过减去两个自传输项，修正这一现象。关于其性质与数值求解，参见文献 [12]。

### 10.2 OT 提供的样本空间梯度

设教师批次固定，学生批次为 $x_i=G_\theta(z_i)$，代价函数为 $c(x_i,y_j)=\lVert x_i-y_j\rVert^2$。当权重固定、最优耦合已经求得且满足相应可微条件时，Envelope Theorem 给出

$$
\nabla_{x_i}\mathrm{OT}_\varepsilon(p_B,q_B)=2\sum_jP_{ij}(x_i-y_j).
$$

因为 $\sum_jP_{ij}=a_i$，定义传输重心

$$
\bar y_i=\frac1{a_i}\sum_jP_{ij}y_j,
$$

便有

$$
-\frac1{a_i}\nabla_{x_i}\mathrm{OT}_\varepsilon(p_B,q_B)=2(\bar y_i-x_i).
$$

因此，带熵正则的 OT 可以提供从当前学生样本指向一组教师样本加权重心的几何方向。Sinkhorn Divergence 还需要计算学生自传输项对样本位置的梯度。

对于相同的二次代价、固定权重和对称的最优自传输矩阵 $P^{pp}$，令 $P^{pq}$ 为学生到教师的耦合，则完整的 Sinkhorn Divergence 样本梯度为

$$
\nabla_{x_i}S_\varepsilon(p_B,q_B)=2\sum_jP^{pq}_{ij}(x_i-y_j)-2\sum_jP^{pp}_{ij}(x_i-x_j).
$$

学生与教师之间的交叉传输项，以及学生自身的传输项，共同决定 Sinkhorn 修正信号。随后可通过 $J_\theta(z_i)^\top$ 将样本梯度转换为生成器参数梯度。

以上推导是二次代价和经验分布下的通用 Sinkhorn 梯度示例，不代表 sDMD 论文的完整训练公式。

### 10.3 sDMD 的自适应修正

根据 sDMD 预印本 [10]，作者从 Integral KL 能量的 Wasserstein Gradient Flow 固定点形式解释 DMD 的优化信号，并使用有限批次估计 Sinkhorn Divergence 来补充几何传输方向。

有限批次的 Sinkhorn 速度估计也存在误差。对于教师分布支持较充分的学生样本，额外的 OT 梯度可能干扰已有的 IKL 引导。因此，论文依据判别器输出，在教师支持较弱的学生样本上增强 Sinkhorn 引导。

概念上，可以将这一类方法表示为

$$
u_{\mathrm{combined}}(x)=u_{\mathrm{IKL}}(x)+\lambda a(x)u_{\mathrm{Sinkhorn}}(x),\qquad a(x)\in[0,1].
$$

其中 $a(x)$ 代表修正的激活程度。这是用于说明原理的通用表达式，具体的判别器、权重与固定点公式以论文为准。样本相关权重还可能使组合向量场不再对应某个简单的固定能量泛函的精确梯度流。

### 10.4 OT-CFM 与 OT 分布蒸馏的优化对象

| 数学对象 | OT-CFM | OT 分布蒸馏 |
|---|---|---|
| 初始分布 | $p_{\mathrm{noise}}$ | 当前学生分布 $p_\theta$ |
| 目标分布 | $p_{\mathrm{data}}$ | 教师目标分布 $q$ |
| OT 的用途 | 选择训练样本配对与概率路径 | 定义分布差异及样本优化方向 |
| 所学习的对象 | 生成 ODE 的速度场 | 少步生成器的参数 |
| 时间变量 | 生成时间 $t$ | 优化时间 $\tau$ 或训练迭代 $k$ |

因此，在 Flow Matching 中寻找噪声与数据的最优耦合，与在 DMD 中寻找学生样本向教师样本的传输方向，属于两个分别定义的数学问题。它们可以组合使用，但各自需要明确端点分布、代价函数和优化目标。

对于文本条件生成，设 $c$ 表示文本提示，应在同一条件下构造学生与教师样本的传输耦合，以比较 $p_\theta(x\mid c)$ 与 $q(x\mid c)$；sDMD 采用了这种做法 [10]。

OT 提供了额外的几何优化信息，其效果仍然取决于传输代价、样本规模和具体训练方式。

---

## 11. 统一理解：生成路径与分布优化

回顾上述方法，可以将其归纳为以下框架：

| 方法 | 主要作用 |
|---|---|
| DDPM | 学习噪声预测并逐步采样 |
| Score-based Model | 学习加噪分布的 Score |
| Probability Flow ODE | 以确定性 ODE 描述采样 |
| DDIM | 使用跨步采样规则 |
| DPM-Solver | 高阶求解扩散 ODE |
| Flow Matching | 学习生成路径的速度场 |
| Rectified Flow | 通过 Reflow 调整生成路径 |
| OT-CFM | 使用 OT 耦合构造训练路径 |
| DMD | 使用 Score Difference 蒸馏少步生成器 |
| DMD2 | 改善 Fake Score 估计及多步学生训练 |
| OT-based Distillation | 用传输代价补充分布匹配 |

其中存在两个具有密切联系的数学问题。

### 11.1 目标分布的生成

$$
p_{\mathrm{noise}}
\xrightarrow{\text{Generative Flow}}
p_{\mathrm{data}}
$$

Diffusion、Flow Matching、Rectified Flow 和 OT-CFM 主要围绕这个问题展开。

其核心是概率路径、速度场与数值求解。

### 11.2 已有生成分布的优化

$$
p_\theta
\xrightarrow{\text{Distribution Optimization}}
p_{\mathrm{teacher}}
$$

DMD、DMD2 及基于 OT 的分布蒸馏主要围绕这个问题展开。

其核心是分布差异度量、分布梯度以及生成器参数优化。

Optimal Transport 可以同时参与这两个问题：

在生成建模中，OT 用于设计噪声分布与目标数据分布之间的传输路径。

在分布蒸馏中，OT 用于衡量并优化学生生成分布与教师分布之间的几何差异。

**从这个角度看，现代扩散及流式生成模型的研究，可以统一到概率分布的表示、传输、演化与优化之中。**

神经网络提供了对噪声、Score、Velocity 和生成映射的参数化能力；微分方程描述概率分布的演化过程；数值方法决定生成过程的求解效率；而 KL Divergence、Optimal Transport 和 Wasserstein Gradient Flow 则为进一步优化生成分布提供了数学工具。

---

## 12. 分布蒸馏中仍待解决的问题

以下问题根据 DMD 及后续工作的已知进展、适用范围和论文局限整理。它们涉及现有方法仍需检验的情形，本文尚无针对这些问题的新实验。

1. **Fake Score 网络的替代范围。** FSF-DMD 已在具有 flow-map 结构的生成器中，用生成器自身的代理速度替代独立 Fake Score 网络 [13]。该论文尚未验证更大模型和文本到图像任务。对于其他学生结构，如何在省去独立网络后仍提供可靠的分布修正方向，仍需研究。

2. **动态学生分布的估计。** DMD2 增加 Fake Score 模型的更新次数 [9]；近期研究表明，辅助模型的容量与生成步信息也会影响训练效果 [14]。当学生分布持续变化时，如何判断 Fake Score 是否跟上当前学生，并按需调整更新成本，仍待研究。

3. **教师引导的可靠区域。** sDMD 用判别器输出判断哪些学生样本需要 Sinkhorn 修正 [10]，作者明确指出还需要更可靠的判据。如何识别教师 Score 引导不足的样本，同时避开有限批次 OT 方向的估计误差，仍是问题。

4. **模式覆盖与训练成本。** sDMD 报告了多样性改进，但条件生成需要为每个条件准备多个教师样本 [10]。如何在有限教师采样与计算预算下维持模式覆盖和生成质量，仍需进一步研究。

---

## References

1. Ho et al., 2020. [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239).
2. Song et al., 2020. [Denoising Diffusion Implicit Models](https://arxiv.org/abs/2010.02502).
3. Song et al., 2020. [Score-Based Generative Modeling through Stochastic Differential Equations](https://arxiv.org/abs/2011.13456).
4. Lu et al., 2022. [DPM-Solver: A Fast ODE Solver for Diffusion Probabilistic Model Sampling in Around 10 Steps](https://arxiv.org/abs/2206.00927).
5. Lipman et al., 2022. [Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747).
6. Liu et al., 2022. [Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow](https://arxiv.org/abs/2209.03003).
7. Tong et al., 2023. [Improving and Generalizing Flow-Based Generative Models with Minibatch Optimal Transport](https://arxiv.org/abs/2302.00482).
8. Yin et al., 2023. [One-step Diffusion with Distribution Matching Distillation](https://arxiv.org/abs/2311.18828).
9. Yin et al., 2024. [Improved Distribution Matching Distillation for Fast Image Synthesis](https://arxiv.org/abs/2405.14867).
10. Kim et al., 2026. [sDMD: Sinkhorn Distribution Matching Distillation](https://arxiv.org/abs/2610.39889). Preprint.
11. Jordan, Kinderlehrer and Otto, 1998. [The Variational Formulation of the Fokker–Planck Equation](https://doi.org/10.1137/S0036141096303359).
12. Feydy et al., 2019. [Interpolating between Optimal Transport and MMD using Sinkhorn Divergences](https://proceedings.mlr.press/v89/feydy19a.html).
13. Kim et al., 2026. [Distribution Matching Distillation without Fake Score Network](https://arxiv.org/abs/2605.19256). Preprint.
14. Wu et al., 2026. [A Better Critic Matters for Distribution Matching Distillation](https://arxiv.org/abs/2610.42135). Preprint.
