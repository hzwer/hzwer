# 用WordPress搭建一个博客

2017-12-29 · [知乎原文](https://zhuanlan.zhihu.com/p/32460439)

用 wordpress 近5年，希望写一些东西能对大家有帮助

链接 [hzwer.com - Home](https://link.zhihu.com/?target=http%3A//hzwer.com/)

我的一些经验写在这里，请不要私下问我其它博客搭建的问题，多用搜索引擎

## 1.用wordpress搭建一个博客

其实很简单，花几个小时折腾一下就和QQ空间发日志没多大区别了，当然程序员可以自己写一个

你需要付费的有域名+主机，com域名的价格在50-70元一年，有些域名商可能第一年比较便宜续费价格比较高需要注意

域名商差别不大，免费域名有.tk之类的。

主机我原来用的是 [枫叶主机](https://link.zhihu.com/?target=http%3A//www.fyzhuji.com/aff.php%3Faff%3D020) 的日本线路，价格很低，速度也还行，支持一键搭建wordpress

后来看 [腾讯云](https://link.zhihu.com/?target=https%3A//cloud.tencent.com/redirect.php%3Fredirect%3D1005%26cps_key%3D4249ed059cee402770facade048ba31b) 的校园计划价格划算而且主机更稳定，就搬过去了，但是需要成年人备案

一般来说，空间100-200M就够用了，我的博客每天访问20000次，流量50G左右供参考

购买完你需要把（主域名 or www）解析到主机的IP上，过几十分钟就能用你的域名访问你的博客啦

通常一键安装后，按照指引完成一些数据库的信息填写，这样你就拥有了一个博客和《你好，世界》，然后慢慢探索吧

## 2.搜索引擎收录

因为搜索引擎给你的域名权重较低，csdn收录就非常快。而且，搜索引擎的爬虫并不知道有一个这样的博客存在，这时候你需要持续发新文章，同时加一些友情链接

顺便可以去各个搜索引擎提交入口提交你的博客

查看一个博客的收录情况，可以在搜索引擎搜索“site: 网址”

## 3.WordPress 主题

我的博客主题是由 [lianyue](https://link.zhihu.com/?target=http%3A//www.lianyue.org/) 开发的，但他重建博客后丢弃了以前的数据，提供一个下载链接

[恋月主题](https://link.zhihu.com/?target=http%3A//hzwer.com/wp-content/themes/ly.zip)

## 4.WordPress 插件

(1) 百度sitemap sitemap 站点地图，作用玄学

(2) Better WordPress Minify 可以优化css和js代码

(3) Category Order and Taxonomy Terms Order 调整分类目录顺序

(4) **Crayon Syntax Highlighter** 使文章美观地显示代码，代码高亮，要设置一个tab等于多少空格，和你的编辑器统一

(5) Link Manager 管理友情链接，我还有些nofollow的插件，不具体展开

(6) WordPress Database Backup 数据库备份

(7) **WP-Cumulus** 标签云，就是右侧的那个球，中文版官方下载不到，在网上找个包在后台安装一下即可

(8) Akismet Anti-Spam 垃圾评论过滤

(9) Batch Cat 支持页面重定向

(10) Login LockDown 后台防爆破

(11) **wpDiscuz** 国内的很多评论插件停止服务以后，可以用这个替代

常见问题是一些页面还是原来的评论框，需要在 评论-WPDISCUZ-Default Form里面把page选项勾上

## 5.浏览量计数器

写个函数调用数据库的信息

```
function cnt() {

global $wpdb;

   $total_views = $wpdb->get_var("SELECT SUM(view) FROM wp_lianyue_post");

echo (int)$total_views+1;

}
```

当然你可以乱编一个数字

## 6.logo制作

我的 logo 是某站标生成网站一键生成

自己手画一个也不错

## 7.支持 tex 数学公式

在footer.php加入

```
<!--Latex开始-->
<script type="text/x-mathjax-config">
MathJax.Hub.Config({
TeX: {
extensions: ["autobold.js"],
} ,
displayAlign: "left"
});
</script>
<style type="text/css">
.MathJax_Display { text-align: left !important; margin: 0em 0em;}
</style>
<script type="text/javascript"src="http://cdn.mathjax.org/mathjax/latest/MathJax.js?config=TeX-AMS_HTML"></script>
<!--Latex结束-->
```

## 8.修改首页文章旁边的默认配图

简单的方法可以查看图片地址，在主机目录把这个地址下的图片更换即可

## 9.查看访问数据

你需要一个统计代码，比如百度统计，官网有教程

通常 cdn 服务商或者主机商也会有一些统计数据

## 10.广告费

我的博客日均 IP3000，PV20000，没用广告联盟是因为赚几百块太麻烦

实际上写博客的收益远大于广告费，不是太火的站没必要折腾

## 11.设置背景音乐

全局的背景音乐用[虾米播播](https://link.zhihu.com/?target=http%3A//www.xiami.com/widget%3Fwidget_from%3D34079201)

我用过的歌单 [动漫游戏ACG轻音乐の钢琴曲](https://link.zhihu.com/?target=http%3A//www.xiami.com/collect/8977607%3Fspm%3Da1z1s.3065917.6862697.37.CGIRov)

[萌就是王道！（萝莉音乐大集合）](https://link.zhihu.com/?target=http%3A//www.xiami.com/collect/584537%3Fspm%3Da1z1s.3065917.6862697.9.CsLXqC)

[拨动心弦的日本纯音乐](https://link.zhihu.com/?target=http%3A//www.xiami.com/collect/32645821%3Fspm%3Da1z1s.3065917.6862697.11.0wTDsO)

文章的背景音乐我用的是网易音乐的外链播放器，在网易音乐中点击一首歌，在歌曲专辑封面下侧有个生成外链播放器，将获得的iframe插件的html代码在撰写新文章时作为嵌入代码

推荐 [RAiNBOW计划](https://link.zhihu.com/?target=http%3A//music.163.com/%23/artist%3Fid%3D1047139) ，真的挺佩服他们的，大家可以支持一下

## 12.CDN 服务提高访问速度

如果你的主机在墙外，推荐免费CDN——[Incapsula](https://link.zhihu.com/?target=https%3A//www.incapsula.com/)

注册完账户后，添加网站，会提示你修改原来的A记录和CNAME记录

修改完生效后网站明显加速，一般生效不会超过2小时

会有个小广告出现在你的站点，只要在mysite-setting-General中把show seal勾去掉即可

每个账户每个月是50G流量，不同的网站可以建立多个账户

我用的是[腾讯CDN](https://link.zhihu.com/?target=https%3A//cloud.tencent.com/redirect.php%3Fredirect%3D1004%26cps_key%3D4249ed059cee402770facade048ba31b)，目前流量水平大概是一年50元流量包
