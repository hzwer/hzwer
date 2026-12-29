# [Diffusion 2] 整流流 Rectified Flow 理论简介

2024-11-27 · [知乎原文](https://zhuanlan.zhihu.com/p/9361591521)

接上文 [[](https://zhuanlan.zhihu.com/p/9140786426)[Diffusion](https://zhuanlan.zhihu.com/p/9361591521) [1] 去噪扩散模型 DDPM 半小时理论扫盲](https://zhuanlan.zhihu.com/p/9140786426)，下一篇 [[Diffusion 3] 缺乏创新性的 DiT](https://zhuanlan.zhihu.com/p/13328906158)

从 [十分钟理解Sampler：从DDPM到Rectified Flow](https://zhuanlan.zhihu.com/p/720151915)，[[ICLR2023] 扩散生成模型新方法：极度简化，一步生成](https://zhuanlan.zhihu.com/p/603740431)，[Hammour Yue：Diffusion学习笔记（十二）——Rectified Flow](https://zhuanlan.zhihu.com/p/638118847) 和 [扩散模型去伪求真，Straightness Is Not Your Need？！](https://zhuanlan.zhihu.com/p/884824542)，学习一下相关的 Rectified Flow

论文地址：[https://openreview.net/forum?id=XVjTT1nw5z](https://link.zhihu.com/?target=https%3A//openreview.net/forum%3Fid%3DXVjTT1nw5z)

> [核心价值](https://www.zhihu.com/question/471098472/answer/1991530744) 以最优传输理论为抓手，将生成模型的采样过程下沉到Wasserstein空间的测地线，打通几何学底层逻辑，发力生成质量引爆点，形成概率分布变换闭环，拉通源域到目标域的全链路，卡位生成模型赛道，造势深度学习风口，布局无监督学习蓝海，沉淀变分推断护城河，赋能生成对抗网络，倒逼模型优化，输出高质量样本反馈，升华生成模型格局，重塑机器学习认知矩阵，击穿传统采样方法研究员心智，打出一套组合拳。

Rectified Flow 希望构造一个“尽量走直线”的连续运动系统（也叫常微分方程 ODE，流模型），直接建模初始分布到目标分布的路径，实现一步生成而不是迭代模拟整个扩散和生成过程

而且作者希望把任何一种数据转换成另一种数据，比从高斯噪声转换成图片更加广泛

### 映射和流模型

要找一个映射 Flow，把 ![Flow(X_0) \rightarrow X_1](https://www.zhihu.com/equation?tex=Flow%28X_0%29+%5Crightarrow+X_1) ，其中 ![X_0](https://www.zhihu.com/equation?tex=X_0) 服从原分布 ![\pi_0](https://www.zhihu.com/equation?tex=%5Cpi_0) ，![X_1](https://www.zhihu.com/equation?tex=X_1) 服从目标分布 ![\pi_1](https://www.zhihu.com/equation?tex=%5Cpi_1)

T 用流模型定义为 ![\frac{d}{dt} Z_t =  v(Z_t, t)，~Z_0\sim \pi_0， \forall t \in [0,1]](https://www.zhihu.com/equation?tex=%5Cfrac%7Bd%7D%7Bdt%7D+Z_t+%3D++v%28Z_t%2C+t%29%EF%BC%8C~Z_0%5Csim+%5Cpi_0%EF%BC%8C+%5Cforall+t+%5Cin+%5B0%2C1%5D) (1)

简单理解有一个 ![Z_0](https://www.zhihu.com/equation?tex=Z_0) 粒子，在 ![t](https://www.zhihu.com/equation?tex=t) 时刻以 ![v(Z_t,t)](https://www.zhihu.com/equation?tex=v%28Z_t%2Ct%29) 为速度运动到 ![Z_1](https://www.zhihu.com/equation?tex=Z_1) ，我们要从数据中建模 v 使得 ![Z_1\sim \pi_1](https://www.zhihu.com/equation?tex=Z_1%5Csim+%5Cpi_1)

以实际计算中常用的 [Euler 法](https://link.zhihu.com/?target=https%3A//yuewen.cn/share/172987800871976960%3Futm_source%3Dshare%26utm_content%3Dweb_linkcopy%26version%3D2) （用函数在当前时间点的斜率来近似下一个时间点的值）在离散时间上近似

![Z_{t+\epsilon} = Z_t + \epsilon v(Z_t, t)](https://www.zhihu.com/equation?tex=Z_%7Bt%2B%5Cepsilon%7D+%3D+Z_t+%2B+%5Cepsilon+v%28Z_t%2C+t%29) (2)

就是个导数的简单应用， ![\epsilon](https://www.zhihu.com/equation?tex=%5Cepsilon) 越小函数近似越好，但是要更大的模拟步数

如果运动轨迹近似于直线，那即使 ![\epsilon=1](https://www.zhihu.com/equation?tex=%5Cepsilon%3D1) ，也不会损失太多精度

### 基于直线的流模型

把数据对 ![X_0 ](https://www.zhihu.com/equation?tex=X_0+) 和 ![X_1](https://www.zhihu.com/equation?tex=X_1) 用一个线性插值连接起来，得到![ ](https://www.zhihu.com/equation?tex=+)并求导，

我们可以得到

![X_t = t X_1 + (1-t) X_0,~~t \in [0,1] ](https://www.zhihu.com/equation?tex=X_t+%3D+t+X_1+%2B+%281-t%29+X_0%2C~~t+%5Cin+%5B0%2C1%5D+) (3)

![\frac{d}{d t} X_t = X_1 - X_0, ~\forall t \in [0,1]](https://www.zhihu.com/equation?tex=%5Cfrac%7Bd%7D%7Bd+t%7D+X_t+%3D+X_1+-+X_0%2C+~%5Cforall+t+%5Cin+%5B0%2C1%5D) (4)

从一般形式 ![ \mathbf x_t = \alpha_t \mathbf x_0 + \sigma_t \boldsymbol \epsilon ](https://www.zhihu.com/equation?tex=+%5Cmathbf+x_t+%3D+%5Calpha_t+%5Cmathbf+x_0+%2B+%5Csigma_t+%5Cboldsymbol+%5Cepsilon+) (5) 来看：

![\begin{cases} \bm x_t = \sqrt{\overline \alpha_t}  \bm x_0 + \sqrt{(1-\overline \alpha_t)}  \bm \epsilon， DDPM \\ \bm x_t = t \bm x_0 +(1-t) \epsilon，Rectified \ Flow \end{cases}](https://www.zhihu.com/equation?tex=%5Cbegin%7Bcases%7D+%5Cbm+x_t+%3D+%5Csqrt%7B%5Coverline+%5Calpha_t%7D++%5Cbm+x_0+%2B+%5Csqrt%7B%281-%5Coverline+%5Calpha_t%29%7D++%5Cbm+%5Cepsilon%EF%BC%8C+DDPM+%5C%5C+%5Cbm+x_t+%3D+t+%5Cbm+x_0+%2B%281-t%29+%5Cepsilon%EF%BC%8CRectified+%5C+Flow+%5Cend%7Bcases%7D)(6)

因为 (4) 并不因果，即过程速度依赖于目标 ![X_1](https://www.zhihu.com/equation?tex=X_1)

我们将 (1) 中的 v 设置成一个神经网络，逼近 (4) 中的速度函数

![\displaystyle  \min_{v} \int_{0}^1 \mathbb{E}_{X_0 \sim \pi_0, X_1 \sim \pi_1} \left[|| (X_1 -X_0) - v(X_t, t) ||^2\right] d t,~~~\text{where}~~~X_t = t X_1 + (1-t) X_0](https://www.zhihu.com/equation?tex=%5Cdisplaystyle++%5Cmin_%7Bv%7D+%5Cint_%7B0%7D%5E1+%5Cmathbb%7BE%7D_%7BX_0+%5Csim+%5Cpi_0%2C+X_1+%5Csim+%5Cpi_1%7D+%5Cleft%5B%7C%7C+%28X_1+-X_0%29+-+v%28X_t%2C+t%29+%7C%7C%5E2%5Cright%5D+d+t%2C~~~%5Ctext%7Bwhere%7D~~~X_t+%3D+t+X_1+%2B+%281-t%29+X_0) (7)

我们就得到了一个可前向模型的速度模型 v，称为 1-Rectified

### 轨迹拉直

![](https://pic3.zhimg.com/v2-11506b52683220e0d256ba6bcafc9e7e_r.jpg)

在训练过程中，如果某个点对![(x_0,x_1)](https://www.zhihu.com/equation?tex=%28x_0%2Cx_1%29)训练好了 ![v_\theta(X_t,t)=X_1-X_0](https://www.zhihu.com/equation?tex=v_%5Ctheta%28X_t%2Ct%29%3DX_1-X_0)

又采样到另一点对![(X_0',X_1')](https://www.zhihu.com/equation?tex=%28X_0%27%2CX_1%27%29)使得![v_\theta(X_t,t)=X_1'-X_0'](https://www.zhihu.com/equation?tex=v_%5Ctheta%28X_t%2Ct%29%3DX_1%27-X_0%27)，而 t 时刻的点同时存在这两点对之间，那么此时就会产生相交，如上图 (a)

因为我们学出来的前向模型是因果的，它被强迫在每个交叉点做出选择，会变成上图 (b) 来避免相交的情况，从图中可以看到 (a)(b) 每个点在每个时刻的边际分布是一样的

作者进一步提出了2-Rectified，即训练时不随机选取点对![(X_0,X_1)](https://www.zhihu.com/equation?tex=%28X_0%2CX_1%29)，而是利用1-Rectified的模型来产生训练的点对 ![(X_0,Flow_1(X_0))](https://www.zhihu.com/equation?tex=%28X_0%2CFlow_1%28X_0%29%29)，对轨迹进行修正

这个过程称为 Reflow，我们可以进行多次迭代修正得到 3-Rectified, 4-Rectified 等，作者说理论上在单调减少传输代价

![](https://pic1.zhimg.com/v2-4932b8deeed38e724a4e015d4cb378f0_r.jpg)

不过在图像生成上，作者说只要 2-Rectified 就能得到足够直的轨迹了

### Reflow 和蒸馏

给定一个配对 ![(X_0,X_1)](https://www.zhihu.com/equation?tex=%28X_0%2CX_1%29) ，要想实现一步生成，也就是 ![X_1 \approx X_0 + v(X_0, 0)](https://www.zhihu.com/equation?tex=X_1+%5Capprox+X_0+%2B+v%28X_0%2C+0%29) ， 通过优化下面的平方误差来可以蒸馏一步模型：

![\displaystyle  \min_v \mathbb{E}\left [||X_1 - X_0 - v(X_0, 0)||^2\right ] ](https://www.zhihu.com/equation?tex=%5Cdisplaystyle++%5Cmin_v+%5Cmathbb%7BE%7D%5Cleft+%5B%7C%7CX_1+-+X_0+-+v%28X_0%2C+0%29%7C%7C%5E2%5Cright+%5D+) (8)

但是 ![(X_0,X_1)](https://www.zhihu.com/equation?tex=%28X_0%2CX_1%29) 的配对关系可能非常复杂，Reflow 只是学习给出正确边际分布（速度）的 flow

而且作者发现随着 Reflow 的不断进行，配对的直线交叉数确实逐渐降低，而蒸馏是不能挑选 or 修正配对的

![](https://pica.zhimg.com/v2-e5a328cb8504c546478f8a59121a135c_r.jpg)

每个红点代表一次随机的两直线交叉的事件。随着reflow，交叉的概率逐渐降低，对应的流模型的轨迹也越来越直。

**理论保证**

**边际分布不变**：当 ![v](https://www.zhihu.com/equation?tex=v) 取得最优值时，对任意时间 ![t](https://www.zhihu.com/equation?tex=t)，我们有 ![Z_t](https://www.zhihu.com/equation?tex=Z_t) 和 ![X_t](https://www.zhihu.com/equation?tex=X_t)的分布相等。因为 ![X_0 \sim \pi_0, X_1 \sim \pi_1](https://www.zhihu.com/equation?tex=X_0+%5Csim+%5Cpi_0%2C+X_1+%5Csim+%5Cpi_1)，因此 ![Z](https://www.zhihu.com/equation?tex=Z) 确实可以将 ![\pi_0](https://www.zhihu.com/equation?tex=%5Cpi_0)转移到 ![\pi_1](https://www.zhihu.com/equation?tex=%5Cpi_1)  
**降低传输损失**：每次 Reflow 都可以降低两个分布之间的传输代价。特别的，Reflow并不优化一个特定的损失函数，而是同时优化所有的凸损失函数  
**拉直流模型轨迹**：通过不停重复Reflow，流模型轨迹的直线性以 ![O(1/k)](https://www.zhihu.com/equation?tex=O%281%2Fk%29) 的速率下降，![k](https://www.zhihu.com/equation?tex=k) 是reflow的次数
