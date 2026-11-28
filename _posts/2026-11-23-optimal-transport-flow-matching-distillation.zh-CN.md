---
title: "Flow Matching 与分布蒸馏"
subtitle: "从概率路径、边缘速度到最优传输"
description: "从 Flow Matching 的概率路径与 DMD 梯度出发，理解 FWCD 如何通过局部 Poisson 近似构造面向 Wasserstein 下降的传输补偿。"
date: 2026-11-23 00:00:00 +0800
lang: zh-CN
permalink: /blog/optimal-transport-flow-matching-distillation/
categories: [生成模型]
tags: [最优传输, Flow Matching, 分布蒸馏, FWCD]
math: true
---

<link rel="stylesheet" href="{{ '/assets/css/distillation-figures.css' | relative_url }}">
<script type="module" src="{{ '/assets/js/distillation-figures.js' | relative_url }}"></script>

在理解生成模型的分布蒸馏时，我遇到一个问题：DMD 用 Teacher 和 Student 分布的 Score 差来更新生成器，Flow Matching 预测的却是速度。既然 Score 差可以换成速度差，那么这两类训练在数学上究竟有什么联系？最优传输又为什么会出现在其中？ <!---->

这个问题可以沿着一次生成过程来理解。Flow Matching 学习速度场，通过数值积分把噪声变成图像；少步蒸馏希望减少积分次数，同时保留 Teacher 的生成分布。在训练中，我们还需要知道当前生成分布与参考分布有什么差异，以及这种差异怎样转化为生成器的参数梯度。

本文接着[之前的笔记](https://conanxu-math.github.io/no-end-for-learning/note.html)，从生成与加噪的记号出发，推导 DMD 的 Score 差与边缘速度差之间的关系，再讨论 Wasserstein 距离平方本身的下降方向。后半篇以 FWCD 为例，说明怎样通过局部 Poisson 近似和弱对偶，把这一传输目标转化为可训练的补偿。全文统一使用瞬时速度讲解。

## 1. 生成与加噪的记号

### 1.1 Flow Matching 学习的是什么

先考虑训练普通的 Flow Matching 模型。取一份数据 $Y\sim Q$ 和独立的高斯噪声 $z\sim\mathcal N(0,I)$，沿两者的连线构造条件路径。这里采用数据端为 $0$、噪声端为 $1$ 的时间约定。

$$
X_s=(1-s)Y+sz,\qquad \frac{dX_s}{ds}=z-Y.
$$

给定这一对端点，速度完全由 $z-Y$ 决定。训练网络时，输入中只有当前位置 $X_s$ 和时间 $s$，不同的端点对可能在同一时刻经过同一个位置。因此平方损失学习的是这些条件速度的后验平均。

$$
\begin{aligned}
\mathcal L_{\mathrm{FM}}(\theta)
&=\mathbb E_{s,Y,z}\|v_\theta(X_s,s)-(z-Y)\|^2,\\
v^*(x,s)&=\mathbb E[z-Y\mid X_s=x].
\end{aligned}
$$

这就是边缘速度场（Marginal Velocity Field）。附录 A 给出了条件期望的推导。条件路径可以是直线，边缘速度场却仍然会随位置和时间变化。沿边缘速度场积分得到的生成轨迹，也未必是条件路径中的某一条直线。

这可以解释为什么少步生成值得单独研究。假设上述独立耦合的速度场已经学得完全准确，在 $s=1$ 处有 $X_1=z$，于是

$$
v^*(z,1)=z-\mathbb E_Q[Y].
$$

如果直接使用一步 Euler 从 $1$ 积分到 $0$，生成结果就会变成 $z-v^*(z,1)=\mathbb E_Q[Y]$。所有噪声都被送到数据均值。这个例子说明，即使瞬时速度准确，过大的积分步长也可能使输出分布发生很大的变化。少步蒸馏需要针对有限步生成过程进行训练。

### 1.2 生成样本与重新加噪

- **生成样本。** 固定一个类别或提示，从噪声 $z\sim p_z$ 出发，Student 用速度网络 $v_\theta$ 走四步，输出 $Z=G_\theta(z)$。$G_\theta$ 表示整个生成过程，采样时间记作 $s$，从 $1$ 走到 $0$。
- **输出分布。** 反复抽取 $z$ 生成的 $Z$ 服从 $$P_\theta=(G_\theta)_\#p_z$$。这是噪声分布经过 $G_\theta$ 后的推前分布。参考分布记作 $Q$。
- **带噪查询。** 生成结束后，再取独立高斯噪声 $\epsilon\sim\mathcal N(0,I)$，并设 $0<t<1$。在这个加噪时间，Student 和参考分布分别变成

$$
\begin{aligned}
x_t&=(1-t)G_\theta(z)+t\epsilon, & x_t&\sim P_{\theta,t},\\
x_t^{Q}&=(1-t)Y+t\epsilon_Q, & Y&\sim Q,\quad x_t^{Q}\sim Q_t.
\end{aligned}
\tag{1.1}
$$

$\epsilon_Q$ 是参考样本的独立高斯噪声。$s$ 用于生成，$t$ 用于给生成端点加噪。即使二者采用相同的时间区间，$x_t$ 也未必是 Student 在生成过程中经过的那个状态。分布蒸馏先比较式 (1.1) 中两边的分布，再把比较结果变成对 $G_\theta$ 的更新。这个区分在理解 Auxiliary 和 Student 各自预测的速度时尤其重要。

---

## 2. 分布蒸馏与 DMD

分布蒸馏希望减小 $P_\theta$ 和 $Q$ 之间的差异。给定一个分布距离，怎样把它变成对刚生成的样本的更新方向？

### 2.1 逐样本回归与分布匹配

以 Teacher 的输出作为参考时，记它的生成映射为 $G_T$。给两个生成器相同的噪声，可以逐样本回归输出。

$$
\mathcal L_{\mathrm{pair}}
=
\mathbb E_z\|G_\theta(z)-G_T(z)\|^2.
\tag{2.1}
$$

分布蒸馏直接比较两个生成器的输出分布。

$$
\boxed{
\min_\theta D(P_\theta,Q).
}
\tag{2.2}
$$

例如，Teacher 把等概率的 $z_1,z_2$ 分别生成猫和狗，Student 把两个输出的顺序交换。两者输出分布相同，式 (2.2) 的距离为零。逐噪声比较时，两个输出各自都有误差。

这里出现了一个和最优传输有关的概念：逐样本回归通过同一个噪声指定了 Teacher 与 Student 输出之间的耦合；分布匹配只约束输出的边缘分布，可以允许其他耦合方式。第 4 节会讨论怎样选择具有较小传输代价的耦合。

### 2.2 加噪分布的 KL 散度

DMD 从同一时刻的两种加噪分布出发，比较它们的 KL 散度，再对加噪时间取平均。

$$
\boxed{
\mathcal L_{\mathrm{DMD}}(\theta)
=
\mathbb E_{t\sim\omega}
\left[
D_{\mathrm{KL}}(P_{\theta,t}\|Q_t)
\right].
}
\tag{2.3}
$$

为什么要重新加噪？高维生成分布可能集中在很窄的区域，直接计算端点分布的密度或 KL 散度很困难。加入高斯噪声后，两个分布都具有平滑的密度，而且可以利用预训练生成模型估计 Score。不同的噪声水平提供不同尺度的分布信息：$t$ 很小时接近生成端点，$t$ 接近 $1$ 时两边逐渐变成标准高斯，原有分布的差异也会减弱。式 (2.3) 中的 $\omega$ 表示时间采样与加权方式；DMD 的实际训练还涉及具体的权重和其他训练项。

当 $t>0$ 时，两种加噪分布都有平滑密度 $p_{\theta,t}$、$q_t$。它们的 Score 就是各自的对数密度关于样本位置的梯度，记作 $s_P(x,t)=\nabla_x\log p_{\theta,t}(x)$ 和 $s_Q(x,t)=\nabla_x\log q_t(x)$。在允许微分与积分交换的条件下，固定 $t$ 的 KL 梯度为

$$
\boxed{
\nabla_\theta
D_{\mathrm{KL}}(P_{\theta,t}\|Q_t)
=
\mathbb E
\left[
\left(\frac{\partial x_t}{\partial\theta}\right)^\top
\bigl(s_P(x_t,t)-s_Q(x_t,t)\bigr)
\right].
}
\tag{2.4}
$$

#### KL 梯度中的 Score 差

把 KL 写成由 $z$ 和 $\epsilon$ 抽样的期望，令 $x_t$ 按式 (1.1) 随 $\theta$ 变化。

$$
D_{\mathrm{KL}}(P_{\theta,t}\|Q_t)
=
\mathbb E_{z,\epsilon}
[\log p_{\theta,t}(x_t)-\log q_t(x_t)].
$$

通过 $x_t$ 求导会得到两项空间梯度。求导还会出现固定 $x$ 时 $\log p_{\theta,t}(x)$ 对 $\theta$ 的显式导数。这个显式导数的期望为

$$
\begin{aligned}
\mathbb E_{P_{\theta,t}}[\partial_\theta\log p_{\theta,t}(x)]
&=\int \partial_\theta p_{\theta,t}(x)\,dx\\
&=\partial_\theta\int p_{\theta,t}(x)\,dx=0.
\end{aligned}
$$

所以式 (2.4) 留下的就是两个 Score 的差。DMD 把来自当前 Student 分布的那一项称为 Fake Score，由单独训练的模型估计。由于 Student 的输出分布随着参数更新而改变，Fake Score 也需要持续跟随这个变化。

### 2.3 用速度差表示 DMD 梯度

给 $X_0\sim P_\theta$ 加噪会得到路径 $X_t=(1-t)X_0+t\epsilon$。每对端点提供的速度是 $\epsilon-X_0$。把所有能到达同一个 $x$ 的端点速度取条件平均，就得到边缘速度 $v_P(x,t)=\mathbb E[\epsilon-X_0\mid X_t=x]$。因为 $\epsilon=X_t+(1-t)(\epsilon-X_0)$，对 $X_t=x$ 取条件期望后，Score 可以写成

$$
s_P(x,t)=-\frac{\mathbb E[\epsilon\mid X_t=x]}{t}
=-\frac{x+(1-t)v_P(x,t)}{t}.
$$

附录 B 给出第一个等号的推导。给参考样本用同样的规则加噪，就有对应的 $s_Q$ 和 $v_Q$。在同一个 $x,t$ 上，两式相减时位置项 $x$ 抵消。

$$
s_P-s_Q
=
-\frac{1-t}{t}(v_P-v_Q).
\tag{2.5}
$$

把式 (2.5) 代入式 (2.4)。

$$
\boxed{
\nabla_\theta
D_{\mathrm{KL}}
=
-\frac{1-t}{t}
\mathbb E
\left[
\left(\frac{\partial x_t}{\partial\theta}\right)^\top
\bigl(v_P(x_t,t)-v_Q(x_t,t)\bigr)
\right].
}
\tag{2.6}
$$

把边缘速度差记为 $$b=v_P-v_Q$$。固定这次算出的方向后，下面这个代理损失对 $$\theta$$ 的梯度就是式 (2.6)。

$$
-\mathbb E\left[
\frac{1-t}{t}
\left\langle x_t,\operatorname{stopgrad}(b)\right\rangle
\right].
$$

速度差给出样本空间里的方向，时间系数来自 Score 换算。因为 $\partial x_t/\partial\theta=(1-t)\,\partial G_\theta/\partial\theta$，梯度会经过加噪公式，再回到生成该样本的 Student。

到这里可以回答开头的一部分疑问。Score 和边缘速度是同一条高斯概率路径的两种表示；DMD 利用它们之间的差异来估计生成分布距离的参数梯度。普通 Flow Matching 的平方损失则直接训练一个网络预测给定路径的速度。两种训练都能使用速度信息，关键在于速度属于哪个分布，以及它最终参与哪一个优化目标。

### 2.4 DMD2 的多步训练

DMD2 还处理了多步生成时会遇到的问题。Student 在第 $k+1$ 步接到的，是自己在第 $k$ 步生成的状态。

$$
x_{k+1}=F_{\theta,k}(x_k)
$$

如果训练时很少见到这些状态，模型在推理时就需要处理训练覆盖不足的输入。DMD2 在训练中模拟 Student 自己的多步生成，让训练能见到这些中间状态，也调整了 Fake Score 的更新频率。这里的状态分布问题与 Student 和 Teacher 的端点分布差异需要分开理解：前者涉及每一步生成器接收的输入，后者是分布蒸馏希望减少的差异。

下面从 Student 走完四步后的端点 $Z$ 开始。每次重新加噪得到的位置随当前 Student 分布而变，Auxiliary 要用新的生成样本追踪这个变化。

---

## 3. 用速度场理解分布蒸馏

### 3.1 速度网络与生成映射

以生成虎斑猫图像为例。Student 接收初始噪声 $$z$$ 和“虎斑猫”这个类别标签。记 $$y_s$$ 为采样时间 $$s$$ 的状态，$$\kappa$$ 为类别标签或文本条件。每次调用 $$v_\theta(y_s,s,\kappa)$$ 都预测当前状态的变化率，$$\theta$$ 是四次调用共用的网络参数。

如果沿网络给出的速度连续积分，记 $$F_\theta(z,s,\kappa)$$ 为从初始噪声出发到时刻 $$s$$ 的状态，则

$$
\partial_s F_\theta(z,s,\kappa)
=
v_\theta\bigl(F_\theta(z,s,\kappa),s,\kappa\bigr),\qquad
F_\theta(z,1,\kappa)=z.
\tag{3.1}
$$

四步 Euler 采样从 $$y_1=z$$ 开始，每步将采样时间减去 $$1/4$$。每次速度预测都读入更新前的状态和时间，以及同一个条件 $$\kappa$$。采样器用当前状态减去 $$1/4$$ 倍的预测速度，得到下一步的状态。

$$
\begin{aligned}
y_{0.75}&=z-\tfrac14 v_\theta(z,1,\kappa),\\
y_{0.50}&=y_{0.75}-\tfrac14 v_\theta(y_{0.75},0.75,\kappa),\\
y_{0.25}&=y_{0.50}-\tfrac14 v_\theta(y_{0.50},0.50,\kappa),\\
y_0&=y_{0.25}-\tfrac14 v_\theta(y_{0.25},0.25,\kappa).
\end{aligned}
\tag{3.2}
$$

从第二行开始，每次速度预测的第一个参数都是上一行算出的状态。四步结束时返回 $$G_\theta(z,\kappa)=y_0=Z$$。这里 $$Z$$ 是生成的 latent，可以交给 VAE 解码成图像。 [Flow Matching 原文](https://arxiv.org/abs/2210.02747)

### 3.2 同一查询上的速度差

第四步结束后，取刚生成的虎斑猫 latent $$Z=y_0=G_\theta(z,\kappa)$$。蒸馏时直接给这份 $$Z$$ 加噪。单独选取加噪时间 $$0<t<1$$，再抽取一份和 $$Z$$ 形状相同的标准高斯噪声 $$\epsilon\sim\mathcal N(0,I)$$。它与生成时用的初始噪声 $$z$$ 独立。例如，这次取 $$t=0.4$$，带噪样本的计算为

$$
x_t=(1-t)Z+t\epsilon,\qquad x_{0.4}=0.6Z+0.4\epsilon.
$$

把刚算好的 $$x_{0.4}$$、加噪时间 $$0.4$$ 和原来的“虎斑猫”标签 $$\kappa$$ 一起送给 Auxiliary 和 Teacher。两个网络各调用一次。Auxiliary 用自己的参数 $$\phi$$ 预测 Student 当前输出分布 $$P_\theta$$ 在这条加噪路径上的边缘速度。Teacher 的参数 $$\theta_T$$ 固定，记 $$v_T=v_{\theta_T}$$，它在同一个位置预测参考分布 $$Q$$ 在相同加噪规则和时间方向下的边缘速度。

$$
\begin{aligned}
\widehat v_P &= v_\phi(x_{0.4},\,0.4,\,\kappa) && (\mathrm{Auxiliary}),\\
\widehat v_Q &= v_T(x_{0.4},\,0.4,\,\kappa) && (\mathrm{Teacher}).
\end{aligned}
$$

两个输出的形状都与 $$x_{0.4}$$ 相同。用 Auxiliary 的预测逐分量减去 Teacher 的预测，这次得到的速度差就是 $$b(x_{0.4},0.4,\kappa)=\widehat v_P-\widehat v_Q$$。对任意选定的加噪时间 $$t$$，同样的计算写作

$$
\boxed{b(x_t,t,\kappa)=v_\phi(x_t,t,\kappa)-v_T(x_t,t,\kappa).}
\tag{3.3}
$$

### 3.3 Auxiliary 的训练目标

沿用刚才的虎斑猫例子，固定四步生成的 $$Z=y_0$$ 和构造 $$x_{0.4}$$ 时用的那份噪声 $$\epsilon$$。让加噪时间 $$t$$ 从 $$0$$ 增到 $$1$$，位置便沿直线从 $$Z$$ 移到 $$\epsilon$$。这条线的速度可以直接求出。

$$
x_t=(1-t)Z+t\epsilon=Z+t(\epsilon-Z),
\qquad \frac{\mathrm d x_t}{\mathrm d t}=\epsilon-Z.
$$

因此，$$t=0.4$$ 决定网络在哪里预测速度，也就是 $$x_{0.4}=0.6Z+0.4\epsilon$$。这对端点给出的目标速度在整条直线上都等于 $$\epsilon-Z$$。训练时，把 $$x_{0.4}$$、时间 $$0.4$$ 和虎斑猫标签 $$\kappa$$ 交给 Auxiliary。若 latent 有 $$d$$ 个分量，这份样本的损失就是预测速度与目标速度逐分量相减、平方后取平均。

$$
\begin{aligned}
\widehat v_P &= v_\phi(0.6Z+0.4\epsilon,\,0.4,\,\kappa),\\
\ell_{0.4}(\phi)
&=\frac{1}{d}\sum_{j=1}^{d}
\big[(\widehat v_P)_j-(\epsilon_j-Z_j)\big]^2.
\end{aligned}
$$

例如，若某个分量上 $$Z_j=1$$、$$\epsilon_j=0$$，该分量的带噪输入就是 $$0.6$$，目标速度是 $$-1$$。若 Auxiliary 预测 $$-0.8$$，这一项的平方误差就是 $$(-0.8-(-1))^2=0.04$$。

一批样本各用自己的 $$Z,t,\epsilon,\kappa$$ 算出均方误差，再取平均。若按分量平方和书写总体目标，省去固定的平均系数 $$1/d$$，就得到

$$
\mathcal L_{\mathrm{aux}}(\phi)
=
\mathbb E_{t,Z,\epsilon,\kappa}
\left\|
v_\phi\bigl((1-t)Z+t\epsilon,t,\kappa\bigr)-(\epsilon-Z)
\right\|^2.
\tag{3.4}
$$

生成这些 $$Z$$ 时固定 Student 的参数 $$\theta$$，将生成结果当作训练数据。反向传播只经过 Auxiliary 的速度预测，优化器只更新它的参数 $$\phi$$。Teacher 的参数 $$\theta_T$$ 固定，它的预测用在式 (3.3) 的速度差 $$b$$ 中，供第 3.4 节更新 Student。

不同的端点对可以经过同一个带噪位置。对这些样本做平方误差回归，最优预测是给定位置、时间和条件时目标速度的条件平均。这就是 Auxiliary 用来估计 Student 边缘速度的依据。

### 3.4 速度差传回 Student

计算 Student 损失时，端点 $$Z=G_\theta(z,\kappa)$$ 的生成计算图保留梯度，当前的速度差 $$b$$ 当作常量。代理损失可以写成

$$
\mathcal L_{\mathrm{instant}}
=
-\mathbb E\left[
\left\langle x_t,\operatorname{stopgrad}(b)\right\rangle
\right].
\tag{3.5}
$$

由 $$x_t=(1-t)G_\theta(z,\kappa)+t\epsilon$$ 得到参数梯度

$$
\nabla_\theta\mathcal L_{\mathrm{instant}}
=
-\mathbb E\left[
(1-t)\left(\frac{\partial G_\theta(z,\kappa)}{\partial\theta}\right)^\top b
\right].
\tag{3.6}
$$

更新 $$\theta$$ 时，梯度依次经过重新加噪和四步采样，传回每一步共用的速度网络。式 (3.5) 直接用 $$b$$ 示范这个过程。当两套速度网络准确给出各自的边缘速度时，对代理损失加上时间权重 $$(1-t)/t$$，就得到式 (2.6) 的加噪 KL 梯度。

### 3.5 局部速度差能反映怎样的分布差异

固定条件和加噪时间 $$t=1/2$$。假设 Student 和参考分布的带噪样本都有两个高斯峰，位置和形状相同。记 $$\varphi_-,\varphi_+$$ 为均值分别是 $$-a,a$$、方差都是 $1$ 的高斯密度。Student 的样本多来自左峰，参考分布则是两峰各半。

$$
p=0.9\varphi_-+0.1\varphi_+,
\qquad
q=0.5\varphi_-+0.5\varphi_+.
$$

按式 (2.5)，瞬时速度差由 $$s_P-s_Q=\partial_x\log(p/q)$$ 给出。两个峰相距很远时，左峰附近 $$p/q$$ 接近常数 $1.8$，右峰附近接近常数 $0.2$。两个峰附近的对数密度比各自变化很小，Score 差主要出现在峰间。 [Wenliang 与 Kanagawa，命题 2](https://arxiv.org/pdf/2008.10087#page=2)

右侧的概率质量要增加，就得有质量越过中点。设想用精确的速度差 $$b$$ 直接移动带噪查询。下节的连续性方程说明，当前穿过中点向右的概率流量等于密度 $$p(0)$$ 乘以速度 $$b(0)$$。在 $$x=0$$，两个 Score 分别是 $$-0.8a$$ 和 $0$，代入式 (2.5) 得到 $$b(0)=0.8a$$。

$$
p(0)b(0)=\frac{0.8a}{\sqrt{2\pi}}e^{-a^2/2}.
$$

峰越远，右侧的比例差越接近 $0.4$，穿过中点的流量却趋近零。这个例子说明，某一点的速度大小与整个区域的概率质量变化之间，还隔着一个密度因子。它讨论的是固定噪声水平下直接移动样本时的局部变化；实际蒸馏还会使用其他噪声水平，并通过生成器参数更新改变整批样本，不能仅凭这个例子判断 DMD 的总体效果。

还有一种办法可以描述两组分布的差异。取一个平滑函数 $f$，在 $x\leq-1$ 时取 $0$，在 $x\geq1$ 时取 $1$。分别在两批样本上求 $f$ 的均值，就能估计右侧的比例差。如果希望改变这项统计量，需要怎样的速度场？这个问题把我们带到了概率流的连续性方程和最优传输。

---

## 4. 概率流与最优传输

前面已经遇到了最优传输的两个入口。Flow Matching 需要在噪声与数据之间指定一条概率路径，端点如何配对会影响这条路径；分布蒸馏需要比较 Student 与参考分布，沿哪个方向移动样本又会影响分布距离的变化。

这两个问题共享一个数学起点：样本怎么走，决定了分布怎么变。连续性方程描述这种关系，Wasserstein 距离则进一步衡量分布之间的传输代价。

### 4.1 连续性方程

让样本沿速度场运动，记传输时间为 $\tau$。初始样本服从 $\rho_0$，运动到 $\tau$ 时服从 $\rho_\tau$。

$$
\frac{dX_\tau}{d\tau}=v_\tau(X_\tau),
\qquad
\rho_\tau=(\Phi_{0\to\tau})_\#\rho_0.
\tag{4.1}
$$

$\Phi_{0\to\tau}$ 是速度场从初始时刻到 $\tau$ 的流映射。若概率流足够光滑，对光滑且紧支撑的测试函数 $h$ 使用链式法则和分部积分，得到

$$
\begin{aligned}
\frac{d}{d\tau}\mathbb E_{\rho_\tau}[h]
&=\int\nabla h(x)^\top v_\tau(x)\rho_\tau(x)\,dx\\
&=-\int h(x)\nabla\cdot(\rho_\tau v_\tau)(x)\,dx.
\end{aligned}
\tag{4.2}
$$

左边也等于 $$\int h(x)\,\partial_\tau\rho_\tau(x)\,dx$$。让等式对所有这样的 $h$ 成立，就得到连续性方程。

$$
\partial_\tau\rho_\tau+\nabla\cdot(\rho_\tau v_\tau)=0.
\tag{4.3}
$$

当一个区域流出的概率质量多于流入时，区域内的概率质量就会减少。式 (4.2) 也给出一个更直接的读法，从样本速度可以算出任意测试函数均值的变化率。FWCD 的局部推导会用到这个量。

### 4.2 最优配对与 Wasserstein 距离

给定两个具有有限二阶矩的分布 $\mu,\nu$，Monge 问题给每个起点 $x$ 指定唯一终点 $T(x)$。在能把 $\mu$ 推到 $\nu$ 的映射中，选择平均移动代价最小的一个。

$$
\inf_{T:T_\#\mu=\nu}
\int c(x,T(x))\,d\mu(x).
\tag{4.4}
$$

Kantorovich 形式允许同一起点的质量分给多个终点。记 $\Pi(\mu,\nu)$ 为两个边缘分布分别是 $\mu,\nu$ 的联合分布集合。使用平方距离作为代价，最小代价就是 $W_2^2$。

$$
W_2^2(\mu,\nu)=
\inf_{\pi\in\Pi(\mu,\nu)}
\int\|x-y\|^2\,d\pi(x,y).
\tag{4.5}
$$

### 4.3 Benamou–Brenier 公式

同一个距离可以通过沿途的速度来计算。Benamou–Brenier 公式在满足连续性方程的所有路径中，寻找总动能最小的一条。 [Benamou & Brenier (2000)](https://doi.org/10.1007/s002119900117)

$$
W_2^2(\mu,\nu)
=\inf_{\rho,v}
\int_0^1\mathbb E_{\rho_\tau}\|v_\tau\|^2\,d\tau,
\tag{4.6}
$$

约束是式 (4.3) 和端点条件 $\rho_0=\mu,\ \rho_1=\nu$。这个动能项会出现在 FWCD 的局部模型里。

### 4.4 位移插值与测地线

若最优配对由映射 $T$ 给出，沿着各自配对的终点做直线插值，会得到一条最优的分布路径。

$$
X_\tau=(1-\tau)X_0+\tau T(X_0),\qquad X_0\sim\mu.
\tag{4.7}
$$

这条路径的分布 $\rho_\tau$ 是常速 $W_2$ 测地线。具体来说，任意两个时刻间的 $W_2$ 距离，等于时间间隔乘以起点到终点的距离。

$$
W_2(\rho_a,\rho_b)=|b-a|W_2(\mu,\nu),
\qquad a,b\in[0,1].
\tag{4.8}
$$

下图用 $t$ 标记传输进度。每个粒子都沿直线走向自己的配对终点，整团粒子则逐渐从圆形变成椭圆形。

<figure id="ot-displacement-animation" class="distillation-figure" data-distillation-figure="coupling">
  <figcaption>
    <strong>OT 位移插值</strong>
    <span>圆形高斯沿最优配对移到倾斜的椭圆高斯</span>
  </figcaption>
  <div class="distillation-rule">
    <span>\(x_t=(1-t)x_0+tT(x_0)\)</span>
    <span class="distillation-readout"><i>t</i> = <output for="coupling-time" class="distillation-current">0.00</output></span>
  </div>
  <canvas class="distillation-plot" role="img" aria-label="二维最优传输中，粒子沿各自的直线走向配对的终点。着重标出一对端点和粒子的当前位置。">
    起点标为 x₀，配对终点标为 T(x₀)。插值时间 t 决定粒子在连线上的位置。
  </canvas>
  <div class="distillation-legend">
    <span class="motion-origin">初始分布</span>
    <span class="motion-points">移动粒子</span>
    <span class="motion-target">目标分布</span>
  </div>
  <div class="distillation-controls">
    <button class="distillation-play" type="button">播放演化</button>
    <label for="coupling-time">插值时间 <i>t</i></label>
    <input id="coupling-time" type="range" min="0" max="1" step="0.01" value="0">
  </div>
</figure>

### 4.5 最优传输怎样进入 Flow Matching

回到第 1 节，线性条件路径的构造其实还包含一个选择：噪声与数据的联合分布。为便于使用从起点到终点的传输记号，下面令 $\tau$ 从 $0$ 增长到 $1$，取 $\xi\sim\mu$、$Y\sim\nu$，并令 $(\xi,Y)\sim\pi\in\Pi(\mu,\nu)$。

$$
X_\tau=(1-\tau)\xi+\tau Y,
\qquad v^*(x,\tau)=\mathbb E[Y-\xi\mid X_\tau=x].
$$

不同耦合会构造出不同的中间分布和边缘速度。条件期望满足 Jensen 不等式，因此

$$
\begin{aligned}
\int_0^1\mathbb E\|v^*(X_\tau,\tau)\|^2\,d\tau
&\leq \int_0^1\mathbb E_\pi\|Y-\xi\|^2\,d\tau\\
&=\mathbb E_\pi\|Y-\xi\|^2.
\end{aligned}
$$

另一方面，这个边缘速度驱动插值分布，满足式 (4.3) 的连续性方程。因此式 (4.6) 给出的 $W_2^2(\mu,\nu)$ 是其动能的下界。在满足动态公式的正则条件下，如果 $\pi$ 本身就是二次代价的最优耦合，两边的界相等，边缘概率流也具有最优传输动能。

这就是 OT-CFM 的数学联系：先利用最优传输选择端点耦合，再用 Flow Matching 的回归目标学习对应的边缘速度。普通 Flow Matching 也可以使用独立耦合；其条件路径依然是直线，但总体概率流一般不具有最优传输动能。实际 minibatch OT 只是在有限批次内近似这种配对。参见 [Tong et al. (2024)](https://arxiv.org/abs/2302.00482)。

### 4.6 用概率流理解 DMD 的 Score 差

最优传输在分布蒸馏中还提供了一种理解梯度的方式。固定第 2 节的加噪时间 $t$，将当前 Student 和参考的带噪密度简写为 $p,q$。考虑另一个演化时间 $\tau$，让 $p_\tau$ 沿向量场 $g_\tau$ 运动，参考密度 $q$ 保持不变。

在密度为正、足够光滑且边界项消失的条件下，使用连续性方程可以得到 KL 散度的变化率：

$$
\begin{aligned}
\frac{d}{d\tau}D_{\mathrm{KL}}(p_\tau\|q)
&=\int \left(\log\frac{p_\tau}{q}+1\right)\partial_\tau p_\tau\,dx\\
&=-\int \left(\log\frac{p_\tau}{q}+1\right)
\nabla\cdot(p_\tau g_\tau)\,dx\\
&=\mathbb E_{p_\tau}\left[(s_{p_\tau}-s_q)^\top g_\tau\right].
\end{aligned}
$$

如果以式 (4.6) 中的平方动能衡量局部移动的代价，就可以在当前分布上选择使 KL 变化率与动能之和最小的方向：

$$
\min_g\;\mathbb E_p\left[\frac12\|g\|^2+(s_p-s_q)^\top g\right].
$$

点态最优方向是 $g^*=s_q-s_p$。代入 KL 变化率可得

$$
\left.\frac{d}{d\tau}D_{\mathrm{KL}}(p_\tau\|q)\right|_{\tau=0}
=-\mathbb E_p\|s_p-s_q\|^2\leq0.
$$

这正是 KL 散度在 Wasserstein 几何下的梯度流方向。在第 2 节的线性高斯路径下，它还可以写成 $g^*=(1-t)(v_P-v_Q)/t$。于是 DMD 中的 Score 差、Flow Matching 中的边缘速度，以及最优传输中的动能度量，有了一个直接的数学联系。

需要区分局部样本移动和参数优化：DMD 通过生成器的 Jacobian 将方向传给参数，更新后的分布一般不会严格按照上述 Wasserstein 梯度流演化。另外，$\tau$ 是这里讨论分布优化时引入的时间，和生成时间 $s$、加噪时间 $t$ 的含义不同。

上述推导明确了 DMD 样本方向的几何含义：它对应 KL 泛函在 Wasserstein 度量下的下降。接下来进一步把 Wasserstein 距离平方作为分布势能，看看这个目标给出怎样的移动方向。

### 4.7 Wasserstein 距离平方的下降方向

固定加噪时间和条件，记当前查询分布为 $$P$$，参考分布为 $$Q$$。如果希望直接减小两者的二次传输代价，可以考虑

$$
\mathcal E_Q(P)=\frac12W_2^2(P,Q).
\tag{4.9}
$$

设 $$P,Q$$ 具有有限二阶矩，$$P$$ 绝对连续，最优映射 $$T_{P\to Q}$$ 存在且唯一，并满足一阶变分所需的可微性与可积性条件。采用半平方距离作为传输代价时，源端 Kantorovich 势 $$\varphi_{\mathrm{OT}}$$ 满足

$$
\operatorname{grad}_{W_2}\mathcal E_Q(P)(x)
=\nabla\varphi_{\mathrm{OT}}(x)
=x-T_{P\to Q}(x).
\tag{4.10}
$$

因此，理想下降方向是

$$
\boxed{d_{\mathrm{OT}}(x)=T_{P\to Q}(x)-x.}
\tag{4.11}
$$

这个方向描述当前位置的质量应怎样移动，以降低 $$\frac12W_2^2(P,Q)$$。第 4.6 节的能量是 KL，这里的能量是 Wasserstein 距离平方；二者都可以在 Wasserstein 几何下求梯度，但通常给出不同方向。

要把式 (4.11) 用于蒸馏，还需要从样本估计相应的传输信息，并把方向传回生成器。FWCD 从另一个可计算的问题入手：已有蒸馏方向能够产生多少分布变化，还需要补充多少？

---

## 5. FWCD：面向 Wasserstein 下降的传输补偿

我最初考虑 FWCD，是希望在蒸馏早期加入一个推动 Student 分布接近参考分布的方向。Student 生成端点重新加噪后得到的查询，可能出现在 Teacher 训练分布中概率较低的区域。减少这种分布差异是否有助于改善监督可靠性，是这一研究的初始问题。目前还需要针对查询分布和监督误差的测量，才能判断这条 OOD 解释是否成立。

第 4.7 节给出希望降低的分布势能。FWCD 接着回答一个训练中的问题：已有速度差 $$b$$ 推动样本时，分布发生了怎样的变化？参考分布 $$Q$$ 和当前分布 $$P$$ 的样本又要求怎样的变化？势函数提供的方向用来补足两者之间的差。

### 5.1 补偿的对象：基础方向尚未提供的分布变化

固定查询时间 $$t$$ 和条件 $$\kappa$$，把 Student 与参考的带噪分布记作 $$P,Q$$。第 4.1 节的连续性方程告诉我们，沿速度场 $$b$$ 移动当前样本时，任意测试函数 $$f$$ 的期望以 $$\mathbb E_P[\nabla f^\top b]$$ 的速率变化。这个速率刻画了基础方向已经产生的分布响应。

FWCD 另行规定当前分布向参考分布靠近的目标速率。若基础方向给某项统计量带来的变化较小，补偿需要推动它；若变化超过目标，补偿也可以沿相反方向调整。关键是比较**目标响应**与**已有响应**，并用最少的额外动能补足其差值。第 5.3 节会从平方目标直接推出这一变量替换。

Wasserstein 的联系来自“满足分布变化要求时选择最小动能方向”。在光滑且接近参考分布的条件下，这个方向与 $$\frac12W_2^2(P,Q)$$ 的理想下降方向一阶一致。具体的 Poisson 推导见附录 C。

### 5.2 从密度松弛到样本弱约束

设随机变量 $X\sim P$，沿很小的位移 $\delta g(X)$ 更新：

$$
X'=X+\delta g(X).
$$

令 $$\widetilde P_\delta=\operatorname{Law}(X')$$。对于足够光滑的测试函数 $f$，

$$
\begin{aligned}
\mathbb E_{\widetilde P_\delta}[f]-\mathbb E_P[f]
&=
\mathbb E_P[f(X+\delta g(X))-f(X)]\\
&=
\delta\mathbb E_P[\nabla f(X)^\top g(X)]
+O(\delta^2).
\end{aligned}
\tag{5.1}
$$

式 (5.1) 给出了沿 $$g$$ 移动时，均值怎样变化。为了指定第 5.1 节提到的目标响应，让当前分布 $$P$$ 向参考分布 $$Q$$ 作线性松弛：

$$
\partial_\tau P_\tau=\lambda(Q-P_\tau),
\qquad P_0=P,\quad \lambda>0.
$$

这条理想路径的解是 $$P_\tau=e^{-\lambda\tau}P+(1-e^{-\lambda\tau})Q$$，每个可积测试函数的期望差都按 $$e^{-\lambda\tau}$$ 缩小。若两边具有有限二阶矩，把 $$P$$ 到 $$Q$$ 的最优耦合和 $$Q$$ 到自身的恒等耦合按同样比例混合，还可得到 $$W_2^2(P_\tau,Q)\leq e^{-\lambda\tau}W_2^2(P,Q)$$。这一上界描述的是指定的理想密度路径。

在 $$\tau=0$$，函数 $$f$$ 的目标均值变化率就是 $$\lambda(\mathbb E_Q[f]-\mathbb E_P[f])$$。估计这个差只需要分别计算两批样本上 $$f$$ 的均值。下面取 $$\lambda=1$$，要求理想总方向在所选的测试函数上实现这个变化率。

$$
\boxed{
\mathbb E_P[\nabla f^\top g]
=
\mathbb E_Q[f]-\mathbb E_P[f].
}
\tag{5.2}
$$

回到样本所在的欧氏空间，在相应可积条件下，取 $$f(x)=x_j$$ 可以比较第 $$j$$ 个坐标的均值。取第 3.5 节的平滑函数可以比较右峰的比例。等式左边由样本的移动方向决定，右边可以直接用两批样本估计。这些函数用于理解弱约束的含义；实际 FWCD 用神经网络拟合对偶势函数。在一般分布上要求约束对所有光滑测试函数成立时，还需保证有限动能解存在。

### 5.3 以速度差作为先验

满足相同分布变化要求的方向可能有很多。用 Wasserstein 动能衡量移动幅度，再用平方距离衡量它与基础蒸馏方向 $$b$$ 的差异。这里 $$\beta\geq0$$，优化 $$g$$ 时固定当前的 $$P$$ 和 $$b$$。

$$
\boxed{
\min_g
\mathbb E_P\left[
\frac12\|g\|^2
+
\frac{\beta}{2}\|g-b\|^2
\right]
}
\tag{5.3}
$$

在满足式 (5.2) 的方向中最小化式 (5.3)。令 $$c_\beta=\beta/(1+\beta)$$。对平方项配方，得到

$$
\begin{aligned}
&\frac12\mathbb E_P\|g\|^2
+\frac{\beta}{2}\mathbb E_P\|g-b\|^2\\
&\quad=\frac{1+\beta}{2}\mathbb E_P\|g-c_\beta b\|^2
+\frac{\beta}{2(1+\beta)}\mathbb E_P\|b\|^2.
\end{aligned}
$$

最后一项与 $$g$$ 无关。于是令 $$u=g-c_\beta b$$，即 $$g=c_\beta b+u$$。式 (5.3) 等价于在满足分布变化要求的方向中，寻找平方动能最小的补偿 $$u$$。把这个变量替换代入式 (5.2)，得到补偿必须完成的响应：

$$
\boxed{
\mathbb E_P[\nabla f^\top u]
=\underbrace{\mathbb E_Q[f]-\mathbb E_P[f]}_{\text{目标响应}}
-\underbrace{c_\beta\mathbb E_P[\nabla f^\top b]}_{\text{已有响应}}.
}
$$

这也给出式 (5.3) 的几何解释：把缩放后的基础方向 $$c_\beta b$$，投影到能够产生目标分布变化的方向集合。若 $$c_\beta b$$ 已满足全部弱约束，最优补偿为零；若它对某项统计量的响应过大，补偿会抵消超出的部分。

### 5.4 势函数梯度与补偿方向

把式 (5.2) 的约束写进拉格朗日函数，记对偶势函数为 $h$。

$$
\begin{aligned}
\mathscr L(g,h)
={}&
\mathbb E_P\left[
\tfrac12\|g\|^2+
\tfrac{\beta}{2}\|g-b\|^2
\right]\\
&+\mathbb E_Q[h]-\mathbb E_P[h]
-\mathbb E_P[\nabla h^\top g].
\end{aligned}
\tag{5.4}
$$

对 $g$ 的点态一阶条件为：

$$
g+\beta(g-b)-\nabla h=0.
$$

整理得到：

$$
(1+\beta)g=\beta b+\nabla h.
$$

因此：

$$
\boxed{
g_h=\frac{\beta b+\nabla h}{1+\beta}.
}
\tag{5.5}
$$

把总方向写成加权后的基础方向和势函数给出的补偿。

$$
g_h=
\underbrace{\frac{\beta}{1+\beta}b}_{\text{Flow 先验}}
+
\underbrace{\frac{1}{1+\beta}\nabla h}_{\text{势函数补偿}}.
\tag{5.6}
$$

由式 (5.5) 可知，最优补偿为 $$u=\nabla h/(1+\beta)$$。代入式 (5.6) 后，补偿满足第 5.3 节通过变量替换得到的弱约束：

$$
\begin{aligned}
\mathbb E_P[\nabla f^\top u]
={}&\mathbb E_Q[f]-\mathbb E_P[f]\\
&-\frac{\beta}{1+\beta}\mathbb E_P[\nabla f^\top b].
\end{aligned}
$$

将等式右边记作 $$R_f$$。它可以通过两组样本和当前速度差估计，衡量这一测试函数上的目标响应还缺多少。如果只匹配这一个函数，且 $$\mathbb E_P\|\nabla f\|^2>0$$，由 Cauchy–Schwarz 不等式可得最小动能补偿及其代价。

$$
\begin{aligned}
u^*(x)&=\frac{R_f}{\mathbb E_P\|\nabla f\|^2}\,\nabla f(x),\\
\mathbb E_P\|u^*\|^2&=\frac{R_f^2}{\mathbb E_P\|\nabla f\|^2}.
\end{aligned}
$$

双峰例子里，$$f$$ 的梯度集中在峰间。那里分到的样本越少，分母就越小，要实现同样的质量变化也就越费动能。两批样本能直接指出比例差，跨峰搬运还取决于学生样本对中间区域的覆盖和可用的补偿幅度。 [FWCD 作者对补偿的解释](https://openreview.net/forum?id=hzIbgmkiLd&noteId=xEdBYNSQIo)

### 5.5 势函数的对偶目标

对式 (5.4) 中依赖 $g$ 的部分做平方配方。

$$
\begin{aligned}
&\frac12\|g\|^2+
\frac{\beta}{2}\|g-b\|^2-
\nabla h^\top g\\
&=
\frac{1+\beta}{2}
\left\|g-\frac{\beta b+\nabla h}{1+\beta}\right\|^2\\
&\quad+
\frac{\beta}{2}\|b\|^2
-\frac{\|\beta b+\nabla h\|^2}{2(1+\beta)}.
\end{aligned}
\tag{5.7}
$$

对 $g$ 取最小值，忽略与 $h$ 无关的 $$\beta\mathbb E_P\|b\|^2/2$$，得到：

$$
\boxed{
\max_h\;
\mathbb E_Q[h]-\mathbb E_P[h]
-
\frac{1}{2(1+\beta)}
\mathbb E_P\|\nabla h+\beta b\|^2.
}
\tag{5.8}
$$

训练时，两组查询分别提供 $$\mathbb E_P[h]$$ 和 $$\mathbb E_Q[h]$$ 的样本估计，Student 查询还用于计算梯度惩罚。用神经网络表示 $$h$$ 后，可以通过自动微分取得所需的输入梯度。

$$
h=h_\psi(x,t,\kappa),
$$

给 $$h$$ 整体加一个常数，目标值和输入梯度都保持原值。训练时可以加一项 gauge 正则，让两组查询上的势值整体维持在零附近。

$$
\mathcal R_{\mathrm{gauge}}
=
\gamma\left(
\frac{\mathbb E_P[h]+\mathbb E_Q[h]}{2}
\right)^2.
\tag{5.9}
$$

### 5.6 势函数梯度和 Score 差

DMD 的核心梯度来源是

$$
s_P-s_Q
=
\nabla_x\log p-\nabla_x\log q.
$$

式 (5.8) 中的 $\nabla h_\psi$ 由下面的优化问题给出。

$$
\max_\psi\;
\mathbb E_Q[h_\psi]-\mathbb E_P[h_\psi]
-
\frac{\mathbb E_P\|\nabla h_\psi+\beta b\|^2}{2(1+\beta)}.
$$

其中的速度差 $$b$$ 来自已有模型，拟合时固定。两组样本给势函数提供的是一组均值差，通过这个目标拟合出的 $$\nabla h_\psi$$ 再进入式 (5.6)，补充 $$b$$ 给出的方向。

### 5.7 合成方向的 OT 联系与适用范围

令 $$g_0^\star$$ 表示 $$\beta=0$$ 时满足式 (5.2) 的最小动能解。加入先验后，需要检查合成方向中哪一部分仍然对应这个解。设弱约束覆盖全部允许的测试函数，有限动能解存在，$$b\in L^2(P)$$，且 $$\beta\ge0$$ 固定且有限。记 $$\Pi_\nabla^P$$ 为加权 $$L^2(P)$$ 中到梯度场闭包的正交投影，并令 $$b_\perp=b-\Pi_\nabla^P b$$。理想解满足

$$
\begin{aligned}
g_\beta^\star
&=g_0^\star+\frac{\beta}{1+\beta}b_\perp,\\
\nabla\cdot(pb_\perp)&=0,\qquad
\Pi_\nabla^P g_\beta^\star=g_0^\star.
\end{aligned}
$$

保留的加权无散度分量对当前密度的瞬时变化贡献为零。结合附录 C 的正则条件，在 $$P_\eta$$ 接近 $$Q$$ 时便有

$$
\boxed{
\Pi_\nabla^{P_\eta}g_\beta^\star
=g_{0,\eta}^\star
=\lambda(T_\eta-\operatorname{Id})
+o_{L^2(\rho\,dx)}(\eta).
}
$$

局部 OT 一致性由此明确对应合成方向的梯度分量。训练中的残差势则满足

$$
\frac{\nabla h_\beta^\star}{1+\beta}
=g_0^\star-\frac{\beta}{1+\beta}\Pi_\nabla^P b.
$$

它补足加权基础方向的梯度分量，与第 4.7 节直接描述 $$\frac12W_2^2$$ 一阶变分的 Kantorovich 势分别定义。这里的 $$g_0^\star$$ 使用与弱约束相同的 $$\lambda$$；从式 (5.2) 起的训练示范取 $$\lambda=1$$。

上述结论针对精确的总体速度场。有限样本和有限容量势函数只能近似求解弱对偶；更新 Student 时，方向还要经过生成映射的 Jacobian、幅度处理和优化器。 [FWCD 原文与公开讨论](https://openreview.net/forum?id=hzIbgmkiLd)

---

## 6. 高斯平移算例

先用一个能算出正确位移的例子来看补偿项。取两个方差相同的一维高斯，均值相差 $1$。

$$
P=\mathcal N(0,1),\qquad Q=\mathcal N(1,1).
$$

把 $$P$$ 整体向右平移 $1$ 就得到 $$Q$$。假设已有方向只给出常数

$$
b=0.4,
$$

选择 $\beta=9$，并限制势函数形式为

$$
h(x)=ax.
$$

因为

$$
\mathbb E_Q[x]-\mathbb E_P[x]=1,
\qquad \nabla h=a,
$$

式 (5.8) 成为

$$
\mathcal J(a)
=
a-\frac{(a+9\times0.4)^2}{2(1+9)}
=
a-\frac{(a+3.6)^2}{20}.
$$

求导：

$$
\mathcal J'(a)
=
1-\frac{a+3.6}{10}.
$$

令 $$\mathcal J'(a)=0$$，得到

$$
a^*=6.4.
$$

最终：

$$
\boxed{
g=\frac{9\times0.4+6.4}{10}=1.
}
$$

在这个平移例子中，目标均值变化是 $1$，加权后的基础方向给出 $0.36$，势函数梯度除以 $1+\beta$ 后给出剩下的 $0.64$。这里限制了势函数为线性函数，对应的是均值的弱约束；得到的常向量恰好也与这两个高斯分布的最优传输位移相同。第 3.5 节的双峰例子需要改的是两峰的样本比例，测试函数在那里追踪的是有多少质量穿过峰间区域。

同样的计算可以画在二维平面上。取协方差相同的两个高斯，均值相差 $(2,1)$，已有方向取 $b=(1.4,0)$。使用线性势函数时，弱约束给出合成位移 $g=(2,1)$。

<figure id="fwcd-compensation-animation" class="distillation-figure" data-distillation-figure="compensation">
  <figcaption>
    <strong>FWCD 的方向补偿</strong>
    <span>二维平移算例，固定 β = 9</span>
  </figcaption>
  <div class="distillation-rule">
    <span>\(g=\frac{\beta b}{1+\beta}+\frac{\nabla h}{1+\beta}\)</span>
    <span class="distillation-readout"><i>τ</i> = <output for="compensation-time" class="distillation-current">0.00</output></span>
  </div>
  <canvas class="distillation-plot" role="img" aria-label="蓝色箭头表示加权的 Flow 方向，青色箭头接在它后面表示势函数补偿。两支箭头的合成方向带着点云移向目标分布。">
    Flow 项为 (1.26, 0)，势函数项为 (0.74, 1)。两项合成为 (2, 1)，点云沿这个方向平移。
  </canvas>
  <div class="distillation-legend">
    <span class="motion-flow">Flow 项</span>
    <span class="motion-velocity">势函数项</span>
    <span class="motion-sum">合成方向 \(g\)</span>
    <span class="motion-target">目标分布</span>
  </div>
  <div class="distillation-controls">
    <button class="distillation-play" type="button">播放补偿</button>
    <label for="compensation-time">位移进度 <i>τ</i></label>
    <input id="compensation-time" type="range" min="0" max="1" step="0.01" value="0">
  </div>
</figure>

这个例子里，线性势函数已经能表达所需的常向量。改变基础方向 $$b$$ 时，最优势函数的斜率会相应变化，合成位移仍由两组样本的均值差决定。训练图像模型时，合成方向还取决于两批样本和势函数的表达能力。下面把这些量放回一轮四步 Student 训练中，看看它们在什么时候算出。

---

## 7. FWCD 训练过程

一轮训练先让 Auxiliary 跟上 Student 当前的输出分布，再更新 Student。下面沿用前文的四步生成例子，基础方向统一采用式 (3.3) 的瞬时速度差，分别生成势函数拟合批次与 Student 更新批次。这段伪代码用于说明弱对偶、补偿合成和梯度回传；原始训练还包含 EMA 势函数与幅度处理，具体配置见论文。

### 7.1 训练中的四个模型

| 角色 | 记号 | 训练责任 | 参数状态 |
| --- | --- | --- | --- |
| Teacher | $v_T$ | 提供参考速度场 | 冻结 |
| Student | $v_\theta,\ G_\theta$ | 每一步用 $v_\theta$ 求速度，积分到终点得到 $G_\theta$ | 更新 $\theta$ |
| Auxiliary | $v_\phi$ | 估计 Student 输出重新加噪后的边缘速度 | 更新 $\phi$ |
| Potential | $h_\psi$ | 拟合势函数，通过输入梯度提供补偿 | 更新 $\psi$ |

### 7.2 Student 的四步采样

把 Student 自己的采样状态记为 $$y_s$$。先采一份初始噪声 $$z\sim\mathcal N(0,I)$$，令 $$y_1=z$$。沿第 3.1 节的时间约定，采样从噪声端积分到数据端。

$$
s:1\longrightarrow0.
$$

Student 先用当前状态和采样时间预测速度，再按 Euler 法更新状态。下一次预测从刚更新的状态出发，四次都用同一组参数 $$\theta$$。

$$
y_{s-\Delta s}
=
y_s-\Delta s\,v_\theta(y_s,s,\kappa),\qquad \Delta s=\frac14.
\tag{7.1}
$$

第一步用 $$z$$、$$s=1$$ 和类别条件预测速度，代入式 (7.1) 得到 $$y_{0.75}$$。后面三步接着更新，第四次更新后的 $$y_0$$ 就是输出。

$$
z=y_1\longrightarrow y_{0.75}\longrightarrow y_{0.50}
\longrightarrow y_{0.25}\longrightarrow y_0=Z.
$$

四步都使用同一个类别条件 $$\kappa$$。接下来的几次计算都从这类生成端点出发。

### 7.3 更新 Auxiliary

先固定 Student 的参数，用它生成一批端点。取其中的一个 $$Z$$，抽取独立噪声 $$\epsilon$$ 和查询时间 $$t$$，构造训练 Auxiliary 的输入。

$$
x_t=(1-t)Z+t\epsilon.
$$

Auxiliary 读入 $$(x_t,t,\kappa)$$，一次前向输出 $$v_\phi(x_t,t,\kappa)$$，以 $$\epsilon-Z$$ 为监督更新自己的参数 $$\phi$$。

$$
\mathcal L_{\mathrm{aux}}
=
\mathbb E\|v_\phi(x_t,t,\kappa)-(\epsilon-Z)\|^2.
\tag{7.2}
$$

### 7.4 计算瞬时速度差

拟合势函数和更新 Student 都需要速度差。给定一个带噪查询，把相同的状态、时刻和类别条件交给 Auxiliary 和 Teacher。

$$
\boxed{b=v_\phi(x_t,t,\kappa)-v_T(x_t,t,\kappa).}
\tag{7.3}
$$

下面先用这一公式计算拟合批次上的 $$b_{\mathrm{fit}}$$，再在更新批次上计算 $$b$$。两次都把所得方向视为常量。

### 7.5 拟合势函数

先构造势函数要比较的两批查询。Student 这边先自行采初始噪声 $$z_{\mathrm{fit}}$$，走完四步得到 $$Z_{\mathrm{fit}}$$。给定的 $$t$$ 用在下一步，决定给这个端点加多少噪声。

$$
Z_{\mathrm{fit}}=G_\theta(z_{\mathrm{fit}},\kappa),
\qquad
x_P=(1-t)Z_{\mathrm{fit}}+t\epsilon_{\mathrm{fit}}.
$$

从同一条件下的参考分布抽取样本，在同一个 $$t$$ 加噪得到 $$x_Q$$。在 Student 查询 $$x_P$$ 上按式 (7.3) 求得 $$b_{\mathrm{fit}}=v_\phi(x_P,t,\kappa)-v_T(x_P,t,\kappa)$$。现在可以用两组查询比较势值，并用速度差约束 $$x_P$$ 处的输入梯度。下式把 $$h_\psi(x,t,\kappa)$$ 简写为 $$h_\psi(x)$$。

$$
\boxed{
\begin{aligned}
\max_\psi\;
&
\mathbb E_Q[h_\psi]-\mathbb E_P[h_\psi]\\
&-\frac{\mathbb E_P\|\nabla_xh_\psi+\beta b_{\mathrm{fit}}\|^2}{2(1+\beta)}.
\end{aligned}
}
\tag{7.4}
$$

拟合时固定两组查询和 $$b_{\mathrm{fit}}$$，只更新势函数参数 $$\psi$$。因为目标中含有输入梯度 $$\nabla_xh_\psi$$，更新 $$\psi$$ 时还需要对这个梯度继续求导。

### 7.6 合成补偿方向

现在重新采一批初始噪声，保留四步生成的计算图。沿用同一个 $$t$$ 给新的生成端点加噪，得到 $$x_t$$。在这个位置按式 (7.3) 重算 $$b$$，并读取刚拟合的势函数的输入梯度。两项在同一个查询上合成 Student 的更新方向。

$$
\boxed{
g=\frac{\beta b+\nabla_x h_\psi(x_t,t,\kappa)}{1+\beta}.
}
\tag{7.5}
$$

### 7.7 Student 的代理损失

有了 $$g$$，就把它作为当前位置的更新方向写入代理损失。

$$
\boxed{
\mathcal L_{\mathrm{student}}
=
-\operatorname{mean}
\left(x_t\odot\operatorname{stopgrad}(g)\right).
}
\tag{7.6}
$$

其中

$$
x_t=(1-t)G_\theta(z,\kappa)+t\epsilon.
$$

因此忽略张量均值归一化常数时：

$$
\boxed{
\nabla_\theta\mathcal L_{\mathrm{student}}
\propto
-(1-t)
\left(\frac{\partial G_\theta}{\partial\theta}\right)^\top g.
}
\tag{7.7}
$$

固定 $$g$$ 后，梯度从 $$x_t$$ 经过加噪公式和四次 Euler 更新传回 Student 参数 $$\theta$$。

### 7.8 瞬时速度的训练伪代码

下面的伪代码接着第 7.2–7.7 节的瞬时速度示范写，Auxiliary 和 Teacher 各在时刻 $$t$$ 前向一次。`z_fit` 生成势函数拟合用的样本，`z_update` 生成更新 Student 用的样本。

```python
# Teacher 固定，Student、Auxiliary、Potential 各用一个优化器

def generate_with_student(z, condition):
    y = z
    for s in (1.0, 0.75, 0.5, 0.25):
        velocity = student_velocity(y, s, condition)
        y = y - 0.25 * velocity
    return y


for role in training_schedule:
    if role == "aux":
        with torch.no_grad():
            Z = generate_with_student(sample_noise(), condition)

        t = sample_time()
        epsilon = sample_noise()
        x_t = (1 - t) * Z + t * epsilon

        target_velocity = epsilon - Z
        pred_velocity = auxiliary(x_t, t, condition)
        loss_aux = mse(pred_velocity, target_velocity)

        update_auxiliary(loss_aux)

    elif role == "student":
        t = sample_time()

        # 先生成势函数拟合用的端点，再加噪
        with torch.no_grad():
            z_fit = sample_noise()
            Z_fit = generate_with_student(z_fit, condition)
            epsilon_fit = sample_noise()
            x_p = (1 - t) * Z_fit + t * epsilon_fit

            reference_sample = sample_reference(condition)
            x_q = (1 - t) * reference_sample + t * sample_noise()

            b_fit = auxiliary(x_p, t, condition) - teacher(x_p, t, condition)

        for _ in range(potential_updates):
            loss_h = weak_dual_loss(
                potential, x_p, x_q, b_fit, t, condition, beta
            )
            update_potential(loss_h)

        # 另采初始噪声，生成更新 Student 用的样本
        z_update = sample_noise()
        Z = generate_with_student(z_update, condition)
        x_t = (1 - t) * Z + t * sample_noise()

        with torch.no_grad():
            v_p = auxiliary(x_t, t, condition)
            v_q = teacher(x_t, t, condition)
            b = v_p - v_q

        grad_h = input_gradient_of_potential(
            potential, x_t.detach(), t, condition
        )

        g = (beta * b + grad_h) / (1 + beta)

        loss_student = -(x_t * g.detach()).mean()
        update_student(loss_student)
```

---

## 8. 方法对照

### 8.1 目标、监督与推理

从前面的推导可以看出，同样一个速度网络，既可以用于生成，也可以用于估计某个分布的边缘速度。理解不同方法时，需要先确定优化目标，再判断训练中使用的速度或梯度属于哪一个分布。

| 方法 | 主要约束对象 | 使用的监督信息 | 推理时的主要计算 |
| --- | --- | --- | --- |
| OT | 两个分布之间的传输计划或速度场 | 端点分布、传输代价 | 视求解方式而定 |
| FM | 给定概率路径的边缘速度 | 条件路径速度 | ODE 速度场积分 |
| OT-CFM | 最优传输耦合构造的概率路径 | OT 配对后的条件路径速度 | ODE 速度场积分 |
| 轨迹映射蒸馏 | Teacher 的流映射 | 同一初始状态对应的 Teacher 终点 | 少步 Student 生成器 |
| DMD | Student 与参考的加噪分布 | 两个 Score 的差 | Student 生成器 |
| 瞬时速度蒸馏 | Student 与参考的加噪分布 | 同一查询上的 $v_\phi-v_T$ | Student 生成器 |
| FWCD 局部补偿 | 具有局部 OT 联系的密度松弛 | 两组样本的期望差、基础速度差和势函数梯度 | Student 生成器 |

### 8.2 蒸馏目标里的速度差

在相同的线性加噪路径上，Score 差可以写成边缘速度差。

$$
s_P-s_Q=-\frac{1-t}{t}(v_P-v_Q).
$$

第 2 节从加噪分布的 KL 导出了这个差及其时间系数。第 3 节用速度差直接给出代理损失的更新方向。比较两个训练目标时，要一起看在什么样本上读取速度、用什么时间权重，以及怎样把方向传回生成器。

### 8.3 区分生成路径、分布路径和优化路径

全文出现了三种时间。把它们放在一起，就能分清公式所描述的运动：

| 时间 | 描述的过程 | 参与的状态 |
| --- | --- | --- |
| $s$ | Student 从噪声开始的生成过程 | $y_s$ |
| $t$ | 对生成端点重新加噪，构造用于蒸馏的查询分布 | $x_t$ |
| $\tau$ | 连续性方程中的分布传输时间，或局部优化中的演化时间 | $X_\tau\sim\rho_\tau$ |

改变 $s$ 会改变一次生成过程中的状态；改变 $t$ 会改变蒸馏比较分布的噪声水平；改变 $\tau$ 则描述给定分布在某个传输或优化向量场下的变化。这三个过程都可以使用速度场语言描述，但它们的数学含义不同。

---

## 9. 常见问题

### Flow Matching 与最优耦合

Flow Matching 学习给定概率路径的速度场。采用 OT 耦合构造路径时，可以引入 OT 几何；采用独立耦合时，一般不会自动得到 $W_2$ 最优路径。

### Flow Matching 本身是否也在匹配分布

从生成结果来看，准确的边缘速度场可以把初始分布传输到目标分布。从训练目标来看，普通 Flow Matching 通常使用条件速度回归，无须直接计算生成端点分布与目标分布的距离。DMD 则在当前生成样本上构造分布距离的梯度，再通过生成映射更新参数。两者都以生成目标分布为目的，但训练信号的来源不同。

### Score 差与速度差的换算条件

在相同线性高斯插值定义下，两个**边缘**速度差和两个 Score 差可以通过时间系数换算。若速度定义、时间方向或参考路径不同，这个公式需要重新检查。

### 多步 Student 的 OOD 问题

四步采样访问的 $$y_s$$ 来自 Student 自己的数值轨迹。蒸馏时，Teacher 还要处理 $$x_t=(1-t)Z+t\epsilon$$ 这类重新加噪的查询。训练早期，这些查询可能出现在 Teacher 训练时较少见到的位置。要判断速度估计是否受影响，需要在相同的噪声水平和条件下比较查询分布与监督可靠性。本文将减少早期 OOD 作为研究动机；局部 OT 一致性与理想路径的收缩性质，还需结合这些测量才能解释实际训练中的 OOD 改善。

### DMD 的 Fake Score 网络

DMD 梯度包含当前 Student 生成分布的 Score。Student 本身的少步速度网络一般没有直接给出这一定义下的边缘 Score，因此往往需要训练额外网络估计。

### Auxiliary 与 Student 各自预测的速度

给一份初始噪声，Student 的速度网络负责算出从 $$y_s$$ 到下一步怎么走。等 Student 输出 $$Z$$ 后，再给 $$Z$$ 加噪。Auxiliary 在这个新查询上做一次速度预测，把结果用于蒸馏更新。

### FWCD 的势函数与 OT 势

第 4.7 节的源端 Kantorovich 势给出 $$\frac12W_2^2$$ 的一阶变分，其负空间梯度是理想 OT 位移。FWCD 的 $$h$$ 是弱约束的残差势，输入梯度用于补足加权基础方向。第 5.7 节的局部 OT 联系针对理想合成方向的梯度分量；这些势函数和方向各有自己的定义。

### 速度差与势函数梯度的权重

$\beta/(1+\beta)$ 和 $1/(1+\beta)$ 分别是基础方向和势函数梯度的系数，拟合得到的势函数本身也随 $\beta$ 改变。在第 5.7 节的完整弱约束下，若 $b$ 属于相应的梯度场空间，则 $b_\perp=0$，理想总解与 $\beta$ 无关。在相应可积条件下，式 (2.5) 的精确瞬时速度差属于这一情形。有限样本、网络拟合与幅度处理会影响实际方向，因而需要单独分析训练中 $\beta$ 的作用。

### 分布差项与梯度能量项

分布差项推动势函数区分 $P,Q$；能量项控制势函数梯度与现有 Flow 方向的关系。二者共同决定优化得到的方向，并使势函数训练具有特定的几何约束。

---

## 10. 从概率路径到 Wasserstein 补偿

固定参考分布后，Wasserstein 距离平方给出一个明确的传输目标。在第 4.7 节的条件下，它的下降方向由最优位移给出。

$$
\mathcal E_Q(P)=\frac12W_2^2(P,Q),
\qquad
-\operatorname{grad}_{W_2}\mathcal E_Q(P)
=T_{P\to Q}-\operatorname{Id}.
$$

给定概率路径，Flow Matching 用条件速度的平均值描述边缘分布的运动。

$$
v^*(x,t)=\mathbb E[\dot X_t\mid X_t=x].
$$

沿同一条线性加噪规则，两个分布的边缘速度差可以写成 Score 差。

$$
s_P-s_Q=-\frac{1-t}{t}(v_P-v_Q).
$$

将 Score 差通过生成映射的 Jacobian 传回参数，就得到 DMD 的核心梯度。

$$
\nabla_\theta D_{\mathrm{KL}}(P_{\theta,t}\|Q_t)
=\mathbb E\left[\left(\frac{\partial x_t}{\partial\theta}\right)^\top(s_P-s_Q)\right].
$$

FWCD 通过弱约束指定希望实现的统计量变化，再从满足要求的方向中选择带 Flow 先验的最小动能解。下面沿用 $\lambda=1$。

$$
\mathbb E_P[\nabla f^\top g]
=\mathbb E_Q[f]-\mathbb E_P[f],
\qquad
g=\frac{\beta b+\nabla h}{1+\beta}.
$$

在第 5.1 节的光滑近目标条件下，理想合成方向的梯度分量与 OT 下降方向一阶一致。这条联系解释了 FWCD 补偿的 Wasserstein 含义，也明确了理论覆盖的范围。有限拟合和参数更新能实现多少传输效果，以及早期查询的监督质量是否改善，仍需在实际训练中检验。

理解这些方法时，需要同时明确当前分布、所优化的分布泛函，以及方向传回生成器的方式。Flow Matching 提供概率路径的速度表示，DMD 给出 KL 的参数梯度，FWCD 则研究怎样利用 Wasserstein 传输的局部结构构造补偿。

---

## 附录 A. Flow Matching 的回归与采样

### A.1 条件路径与速度回归

本附录用 $t$ 表示从噪声到数据的时间。先选好噪声和数据的端点配对，再从中取一对 $(\xi,Y)$，其中 $\xi\sim p_{\mathrm{noise}}$、$Y\sim p_{\mathrm{data}}$。在固定的端点对之间做匀速插值。

$$
X_t=(1-t)\xi+tY,\qquad \dot X_t=Y-\xi.
\tag{A.1}
$$

网络读入当前位置和时刻，以这对端点确定的速度为回归目标。

$$
\mathcal L_{\mathrm{CFM}}(\theta)
=
\mathbb E_{t,\xi,Y}\left[
\left\| v_\theta(X_t,t)-(Y-\xi) \right\|^2
\right].
\tag{A.2}
$$

### A.2 边缘速度的条件期望

不同的端点对可能在同一时刻经过同一位置。速度网络只看到 $x,t$，平方损失会让它回归这些速度的条件平均。

$$
v^*(x,t)=\mathbb E[Y-\xi\mid X_t=x].
\tag{A.3}
$$

对任意平方可积的随机向量 $U$，给定可观测变量 $X$，取条件平均 $m(X)=\mathbb E[U\mid X]$。将误差写成 $f(X)-m(X)+m(X)-U$，交叉项为零，因为 $\mathbb E[m(X)-U\mid X]=0$。所以

$$
\mathbb E\|f(X)-U\|^2
=
\mathbb E\|f(X)-m(X)\|^2
+
\mathbb E\|U-m(X)\|^2.
\tag{A.4}
$$

第二项与 $f$ 无关，第一项在 $f=m$ 时为零。固定 $t$，令 $U=Y-\xi$、$X=X_t$ 即得到式 (A.3)。

### A.3 端点怎样配对

可以独立抽取噪声和数据端点，也可以用第 4 节的二次代价最小化来配对。

$$
\pi(\xi,y)=p_{\mathrm{noise}}(\xi)p_{\mathrm{data}}(y),
\qquad
\pi^*\in\arg\min_{\pi\in\Pi(p_{\mathrm{noise}},p_{\mathrm{data}})}
\mathbb E_\pi\|Y-\xi\|^2.
\tag{A.5}
$$

两种配对会改变中间的插值分布和条件平均速度。OT-CFM 可以在训练批次内做 OT 配对，得到总体最优耦合的有限样本近似。

### A.4 沿速度场生成样本

生成时先采样噪声，再沿网络给出的速度求解 ODE。显式 Euler 法在每个时间步用当前状态估计一次速度。

$$
\frac{dX_t}{dt}=v_\theta(X_t,t),
\qquad
X_{t_{k+1}}=X_{t_k}+(t_{k+1}-t_k)v_\theta(X_{t_k},t_k).
\tag{A.6}
$$

一次速度场评估记作一次 NFE。步数很少时，数值积分误差和速度估计误差都会影响生成结果。

<figure id="flow-matching-animation" class="distillation-figure" data-distillation-figure="matching">
  <figcaption>
    <strong>Flow Matching 的概率流</strong>
    <span>一个高斯演化为双峰高斯混合</span>
  </figcaption>
  <div class="distillation-rule">
    <span>\(\dot x_t=v_t(x_t)\)</span>
    <span class="distillation-readout"><i>t</i> = <output for="matching-time" class="distillation-current">0.00</output></span>
  </div>
  <canvas class="distillation-plot" role="img" aria-label="粒子沿由条件期望给出的速度场运动。箭头显示选中粒子在当前时刻的速度。">
    在这个解析例子中，独立耦合给出边缘速度。沿该速度积分，初始点云逐渐分成两簇。
  </canvas>
  <div class="distillation-legend">
    <span class="motion-origin">初始分布</span>
    <span class="motion-points">粒子位置 \(x_t\)</span>
    <span class="motion-velocity">局部速度 \(v_t(x_t)\)</span>
    <span class="motion-target">目标分布</span>
  </div>
  <div class="distillation-controls">
    <button class="distillation-play" type="button">播放演化</button>
    <label for="matching-time">积分时间 <i>t</i></label>
    <input id="matching-time" type="range" min="0" max="1" step="0.01" value="0">
  </div>
</figure>

---

## 附录 B. Score 与边缘速度的推导

### B.1 从条件密度求边缘 Score

沿第 1 节的加噪方向，设 $X_0\sim P$、$\epsilon\sim\mathcal N(0,I)$ 且相互独立。对 $0<t<1$，条件分布与对应的 Score 为

$$
X_t\mid X_0\sim\mathcal N((1-t)X_0,t^2 I),
\qquad
\nabla_x\log p_t(x\mid X_0)
=-\frac{x-(1-t)X_0}{t^2}.
\tag{B.1}
$$

对 $p_t(x)=\int p_t(x\mid x_0)\,dP(x_0)$ 在 $x$ 上求导，再除以 $p_t(x)$，就得到边缘 Score 作为条件 Score 的平均。代入 $X_t=(1-t)X_0+t\epsilon$ 后，

$$
s_P(x,t)=\nabla_x\log p_t(x)
=\mathbb E[\nabla_x\log p_t(x\mid X_0)\mid X_t=x]
=-\frac{1}{t}\mathbb E[\epsilon\mid X_t=x].
\tag{B.2}
$$

### B.2 线性插值的边缘速度

固定端点和噪声时，路径速度为 $\epsilon-X_0$。在同一个位置对到达该处的路径取平均，便得到边缘速度。由 $\epsilon=X_t+(1-t)(\epsilon-X_0)$ 可得

$$
v_P(x,t)=\mathbb E[\epsilon-X_0\mid X_t=x],
\qquad
\mathbb E[\epsilon\mid X_t=x]=x+(1-t)v_P(x,t).
\tag{B.3}
$$

代入式 (B.2)，得到

$$
s_P(x,t)=-\frac{x+(1-t)v_P(x,t)}{t}.
\tag{B.4}
$$

对参考分布 $Q$ 采用同样的加噪规则，并在同一个 $x,t$ 计算两边的 Score，就得到第 2.3 节的速度差公式。

### B.3 一般高斯日程

令 $X_t=\alpha_t X_0+\sigma_t\epsilon$，其中 $\alpha_t,\sigma_t$ 可微且在讨论的时间内非零。沿用式 (B.2) 的条件期望推导，

$$
\mathbb E[\epsilon\mid X_t=x]=-\sigma_t s(x,t),
\qquad
\mathbb E[X_0\mid X_t=x]=\frac{x+\sigma_t^2s(x,t)}{\alpha_t}.
\tag{B.5}
$$

对路径速度 $\dot\alpha_t X_0+\dot\sigma_t\epsilon$ 取条件期望，得到

$$
v(x,t)=\frac{\dot\alpha_t}{\alpha_t}x
+
\left(
\frac{\dot\alpha_t\sigma_t^2}{\alpha_t}
-\dot\sigma_t\sigma_t
\right)s(x,t).
\tag{B.6}
$$

代入 $\alpha_t=1-t$、$\sigma_t=t$，可恢复线性加噪路径上的式 (B.4)。

---

## 附录 C. 局部 OT 方向的 Poisson 推导

固定加噪时间和条件，在平坦环面上考虑参考分布 $$Q=\rho\,dx$$ 与当前分布 $$P_\eta=p_\eta\,dx$$，其中

$$
p_\eta=\rho+\eta\sigma,\qquad
\int\rho\,dx=1,\quad \int\sigma\,dx=0.
$$

设 $$\rho,\sigma$$ 光滑，$$\rho\geq\rho_{\min}>0$$，且 $$\lvert\eta\rvert$$ 足够小，使 $$p_\eta\geq\rho/2$$。假设二次代价最优映射 $$T_\eta:P_\eta\to Q$$ 在 $$\eta=0$$ 附近具有经过恒等映射的可微正则分支。令零均值周期势函数 $$\chi$$ 满足

$$
-\nabla\cdot(\rho\nabla\chi)=\sigma.
\tag{C.1}
$$

OT 映射的局部展开给出

$$
T_\eta-\operatorname{Id}
=-\eta\nabla\chi+o_{L^2(\rho\,dx)}(\eta).
\tag{C.2}
$$

规定当前密度以 $$\lambda(\rho-p_\eta)$$ 的速率向参考密度演化。满足这一要求的最小动能速度场 $$g_{0,\eta}^\star=\nabla h_{0,\eta}$$ 解另一个 Poisson 方程：

$$
-\nabla\cdot(p_\eta\nabla h_{0,\eta})
=\lambda(\rho-p_\eta)
=-\lambda\eta\sigma.
\tag{C.3}
$$

令 $$r_\eta=h_{0,\eta}+\lambda\eta\chi$$。将式 (C.1) 与式 (C.3) 相减，得到

$$
\int p_\eta\nabla r_\eta\cdot\nabla f\,dx
=\lambda\eta^2\int\sigma\nabla\chi\cdot\nabla f\,dx.
$$

取 $$f=r_\eta$$，利用 $$p_\eta\geq\rho/2$$ 和 Cauchy–Schwarz 不等式，可得

$$
\|\nabla r_\eta\|_{L^2(\rho\,dx)}
\leq 2\lambda\eta^2
\left\|\frac{\sigma}{\rho}\right\|_\infty
\|\nabla\chi\|_{L^2(\rho\,dx)}.
$$

于是

$$
\boxed{
g_{0,\eta}^\star
=-\lambda\eta\nabla\chi+O_{L^2(\rho\,dx)}(\eta^2)
=\lambda(T_\eta-\operatorname{Id})
+o_{L^2(\rho\,dx)}(\eta).
}
\tag{C.4}
$$

式 (C.4) 给出正文所用的局部 OT 联系。它针对精确的总体最小动能场；正文第 5.7 节再处理已有方向 $$b$$ 的贡献。

---

## 参考文献与进一步阅读

以下链接主要指向论文原文和正式论文页面。

1. **Brenier (1991)**. *Polar Factorization and Monotone Rearrangement of Vector-Valued Functions*. Communications on Pure and Applied Mathematics.
2. **Benamou & Brenier (2000)**. [A Computational Fluid Mechanics Solution to the Monge–Kantorovich Mass Transfer Problem](https://doi.org/10.1007/s002119900117). Numerische Mathematik, 84, 375–393.
3. **Villani (2008)**. *Optimal Transport: Old and New*. Springer.
4. **Lipman et al. (2023)**. [Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747). ICLR 2023.
5. **Liu, Gong & Liu (2023)**. [Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow](https://arxiv.org/abs/2209.03003). ICLR 2023.
6. **Tong et al. (2024)**. [Improving and Generalizing Flow-Based Generative Models with Minibatch Optimal Transport](https://arxiv.org/abs/2302.00482). TMLR.
7. **Yin et al. (2024)**. [One-step Diffusion with Distribution Matching Distillation](https://arxiv.org/abs/2311.18828). CVPR 2024.
8. **Yin et al. (2024)**. [Improved Distribution Matching Distillation for Fast Image Synthesis (DMD2)](https://arxiv.org/abs/2405.14867). NeurIPS 2024.
9. **Wenliang & Kanagawa (2021)**. [Blindness of Score-Based Methods to Isolated Components and Mixing Proportions](https://arxiv.org/abs/2008.10087).
10. **FWCD**. [Flow-Guided Wasserstein Compensation Distillation — OpenReview](https://openreview.net/forum?id=hzIbgmkiLd).
11. **已有笔记入口**. [学海无涯 · 笔记](https://conanxu-math.github.io/no-end-for-learning/note.html).

## 引用本文

<div class="citation-copy" data-copied="已复制" data-failed="复制失败，请手动复制下方条目。" hidden>
  <button type="button" aria-controls="biblatex-entry">复制引用</button>
  <span role="status"></span>
</div>

{% raw %}
```bibtex
@online{xu2026flowmatchingdistillation,
  author = {Xu, Conan},
  title  = {{Flow Matching} 与分布蒸馏},
  date   = {2026-11-23},
  url    = {https://conanxu-math.github.io/blog/optimal-transport-flow-matching-distillation/}
}
```
{: #biblatex-entry}
{% endraw %}
