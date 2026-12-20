# LCP 66. 最小展台数量

[力扣中国站原题](https://leetcode.cn/problems/600YaG/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCP.md)

展台可以跨日重复使用，求满足每天各类型需求的最少总数。

## 逐类型保留单日最大需求

每天分别统计每种类型的数量，使用多重集合的并运算保留该类型到目前为止出现过的最大次数，最后求和。

## 为什么成立

任一类型都至少要准备其最高单日需求量。按这个数量准备后，该类型每天都够用，不同类型互不替代，故各自下界可同时达到。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def minNumBooths(self, demand):
        need = Counter()
        for row in demand:
            need |= Counter(row)
        return sum(need.values())
```

时间为 O(S)，S 为需求总长度，字母表固定，辅助空间为 O(Σ)，Σ 至多为 26。

## 边界与验证

同一天内多个同类需求要同时满足。跨日时只比较峰值，不累加。

本地通过 2 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 字符串 · 计数

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
