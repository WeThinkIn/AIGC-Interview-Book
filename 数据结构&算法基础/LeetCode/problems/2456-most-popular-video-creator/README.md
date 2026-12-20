# 2456. 最流行的视频创作者

[力扣中国站原题](https://leetcode.cn/problems/most-popular-video-creator/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2401-2500.md)

找出总播放量最高的全部创作者，并为每人给出播放量最高且同分时编号字典序最小的视频。

## 分开维护创作者总播放量与代表视频

按创作者累加所有视频播放量，同时以负播放量、视频编号组成键，保留每个人最小的键。最后筛选出总量等于全局最大值的所有创作者。

## 为什么成立

总播放量决定谁入选，单个视频的次序只决定该创作者的代表作，两项统计可以独立更新。负号让较大播放量优先，第二个键负责打破平局。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def mostPopularCreator(self, creators, ids, views):
        total = Counter()
        best = {}
        for c, name, v in zip(creators, ids, views):
            total[c] += v
            key = (-v, name)
            if c not in best or key < best[c]:
                best[c] = key
        peak = max(total.values())
        return [[c, best[c][1]] for c in total if total[c] == peak]
```

时间为 O(n)，辅助空间为 O(d)，d 为创作者人数。

## 边界与验证

全部播放量均为零时所有创作者都应返回。相同创作者的每一条视频记录都要贡献播放量。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 字符串 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
