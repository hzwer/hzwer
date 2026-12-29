# 「强化学习」DDPG 的 PyTorch 实现

2018-02-01 · [博客原文](https://hzwer.com/8879.html)

博客文章被回档了一个月，本文重发

和 [@Memphis](https://www.zhihu.com/people/128c1f9a0a405f900c90c40266122f7c), [@邹雨恒](https://www.zhihu.com/people/0629e2c83d720d6b5e9df693a40c3220)

一起实现的用来做强化学习实验的框架

目前还在继续完善，实现一些算法或者技巧

相比之前我们 Learning to run 比赛乱得可怕的代码，目前的架构、兼容性和实现程度还比较可以接受

默认参数在CartPole，Pendulum，BipedalWalker等环境中都有比较不错的表现

在我的 mac 上训练 CartPole 需要这么些行代码「一键完成 CartPole」

```console
$ conda create --name pybullet python=3.6
$ source source activate pybullet
// 建议使用 anaconda
$ conda install pytorch
$ pip install gym
$ pip install tensorboardX
// 以上是安装依赖
$ git clone https://github.com/megvii-rl/pytorch-gym
$ cd pytorch-gym
$ python main.py --env CartPole-v0 --discrete --debug --vis
// --discrete 是把输出取 argmax 强行离散
```

进一步了解移步 [https://github.com/megvii-rl/pytorch-gym](http://link.zhihu.com/?target=https%3A//github.com/megvii-rl/pytorch-gym)

下一步想把我们的一些发现再做做实验 [https://arxiv.org/pdf/1712.08987.pdf](http://link.zhihu.com/?target=https%3A//arxiv.org/pdf/1712.08987.pdf)

本机 CartPole-v0，随机 warmup 1000 step 后非常快地完成

![](https://hzwer.com/wp-content/uploads/2018/02/cartpole.jpg)

在服务器的 gpu 上训 BipedalWalker-v2，两小时的曲线

![](https://hzwer.com/wp-content/uploads/2018/02/bipedal.jpg)
