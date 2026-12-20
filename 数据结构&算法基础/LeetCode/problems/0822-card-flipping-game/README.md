# 822. 翻转卡片游戏

[力扣中国站原题](https://leetcode.cn/problems/card-flipping-game/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0801-0900.md)

每张卡可以独立翻转，求能够出现在背面且不出现在任何正面的最小值。

## 只排除同一张卡片两面相同的值

统计无法从正面消除的数，也就是至少有一张卡两面都是这个数的情况。再从全体卡面中选最小的其他数。

## 为什么成立

若一张卡两面相同，翻转也无效。否则针对一个给定候选，每张含它的卡都能把它放到背面，且卡与卡之间互不影响。

## Python 3 实现

```python
from itertools import chain


class Solution:
    def flipgame(self, fronts, backs):
        blocked = {x for x, y in zip(fronts, backs) if x == y}
        return min((x for x in chain(fronts, backs) if x not in blocked), default=0)
```

时间为 O(n) 期望，辅助空间为 O(n)。

## 边界与验证

同一数在不同卡片上重复并不构成冲突。如果没有可用值则返回零。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
