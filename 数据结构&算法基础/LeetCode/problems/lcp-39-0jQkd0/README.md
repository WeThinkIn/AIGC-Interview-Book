# LCP 39. 无人机方阵

[力扣中国站原题](https://leetcode.cn/problems/0jQkd0/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCP.md)

允许任意重排位置，求从初始颜色图案变到目标颜色图案最少需要改色的数量。

## 只统计目标图案缺少的各颜色数量

分别统计两张图案的颜色频数，计算每种颜色超出原有数量的正差并求和。

## 为什么成立

每个缺少的颜色位置都至少需要一次改色。两张图案格数相同，过剩数量总和恰好等于缺口，任意重排后逐个补足即可达到下界。

## Python 3 实现

```python
from collections import Counter
from itertools import chain


class Solution:
    def minimumSwitchingTimes(self, source, target):
        have = Counter(chain.from_iterable(source))
        need = Counter(chain.from_iterable(target))
        return sum((need - have).values())
```

时间为 O(mn)，辅助空间为 O(u)，u 为不同颜色数。

## 边界与验证

位置变化没有代价，只需比较颜色的多重集合。不要同时累加短缺与富余。

本地通过 2 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 计数 · 矩阵

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
