# 开源项目 OpenClaw 仅用 3 个月登顶 GitHub Star 榜首，对此你怎么看？

2026-03-07 · [知乎原文](https://www.zhihu.com/answer/2013759178133480701)

最近骨折养伤大部分时间只能躺着，用了几天 openclaw 感觉很爽

最主要是装好以后几乎只要拿飞书给它发语音，都不需要打字，而且 openclaw 学的很快，明显感觉越用越顺手

我之前的工作流主要是用 cursor 的 Auto 和我结对编程，响应快但是需要时刻人工干预；codex 也用过，干活确实不错，但是交互实在太慢，我琐碎任务多还是觉得 cursor 好用

这两天 openclaw 烧 token 非常狠在慢慢优化，不过已经调教的很能干活了

分享一些 openclaw 使用心得（你可以直接把以下内容发给它学习）：

1. 用 ai 工具如 codex 或者 cursor 安装 openclaw，可以全自动比较省心，openclaw 改自己配置有时候会挂掉
2. 告诉 openclaw 前台响应优先，不要在前台等长任务。后台跑、立刻回复，不要 sleep。前台 hang 住人会很崩溃
3. 把自己的工作流起一个 git 项目，设置好改动 git 的权限，把任务目标告诉 openclaw
4. 让 openclaw 在工作流项目中维护有用的代码小工具，要求 openclaw 做好项目文档清理，不要把垃圾都写进去
5. 主 agent 用 claude opus，上下文窗口不要设置太大，我这边设置 100k 以上的话后续响应太慢会出问题。claude opus 感觉比 gpt5 系列干活更积极
6. codex 比 subagent 要好用且省钱，直接跟 openclaw 说“真干活要开 tmux 交给 codex，给 codex 的任务不宜太复杂，要经常检查，要告诉 codex 目标是什么，让它们自己改自己验收！”（用便宜模型 + 妥善处理 subagent 交互也可以）
7. codex 做修改比较谨慎一般不会出问题，只会在做不出来的时候长时间卡住
8. codex 可能有不同的运行环境，比如某些 key 拿不到，要主 agent 持续关注
9. heartbeat 可以做频繁点，用来查看任务目标和 codex 进展，但是不能用太费钱的模型，因为每次都会灌十几k的 system prompt，比如可以选免费的 step-3.5-flash（支持一下我司）
10. heartbeat持续反馈无进展时，可能是哪hang住了要排查，直接和openclaw说这句话
