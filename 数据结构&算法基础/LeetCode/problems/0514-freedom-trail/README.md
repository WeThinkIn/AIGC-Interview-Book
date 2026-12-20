# 514. 自由之路

[力扣中国站原题](https://leetcode.cn/problems/freedom-trail/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0501-0600.md)

[本题判题记录](https://leetcode.cn/problems/freedom-trail/submissions/764053178/)已核对 303/303 个用例。运行时间 24 ms，击败 **96.00%**，内存 18.9 MB，击败 100.00%。 [查看同语言对比](../../官方判题.md)

转动圆环并按键，按顺序拼出给定字符串。

## 按左右最近目标转移

按字符收集有序位置。每次从可能的当前位置二分查找两个方向最近的目标，更新到达代价。相邻相同字符不用再转动，按键次数最后一并加上。

## 为什么成立

沿任一方向去更远的相同字符，必先路过最近的那一个。提前在最近处按键再继续走原路线不会多走，故总有最优方案只考虑两个最近目标。

## Python 3 实现

```python
from bisect import bisect_left
from collections import defaultdict


class Solution:
    def findRotateSteps(self, ring, key):
        where = defaultdict(list)
        for i, c in enumerate(ring):
            where[c].append(i)
        n = len(ring)
        cost = {0: 0}
        previous = None
        for c in key:
            if c == previous:
                continue
            previous = c
            indices = where[c]
            nxt = {}
            for i, steps in cost.items():
                t = bisect_left(indices, i)
                for j in (indices[t - 1], indices[t % len(indices)]):
                    gap = abs(i - j)
                    value = steps + min(gap, n - gap)
                    if j not in nxt or value < nxt[j]:
                        nxt[j] = value
            cost = nxt
        return min(cost.values()) + len(key)
```

时间为 O(n + mn log(n+1))，n 为环长，m 为关键词长度，辅助空间为 O(n)。

## 边界与验证

下标零与末尾相邻。初始位置是零，重复字符省下的是转动，按键次数仍等于关键词长度。

本地通过 2 组公开输入和 50 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

深度优先搜索 · 广度优先搜索 · 字符串 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
