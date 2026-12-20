# 1140. 石子游戏 II

[力扣中国站原题](https://leetcode.cn/problems/stone-game-ii/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1101-1200.md)

两人轮流从开头取一到两倍 M 堆石子，并把 M 更新为原值与取堆数的较大者，求先手最多可得石子数。

## 从剩余总数中扣掉对手能取得的最大值

先求后缀和。对当前位置和 M 缓存行动方的最优得分，枚举所有合法取法，选择让对方在剩余局面中得分最少的一种。

## 为什么成立

每局剩余石子最终都被双方瓜分，行动方得分等于剩余总和减去对手得分。取走的堆数严格为正，递归总能缩小问题。

## Python 3 实现

```python
from functools import cache


class Solution:
    def stoneGameII(self, piles):
        n = len(piles)
        suffix = [0] * (n + 1)
        for i in range(n - 1, -1, -1):
            suffix[i] = suffix[i + 1] + piles[i]

        @cache
        def best(i, m):
            if i + 2 * m >= n:
                return suffix[i]
            return suffix[i] - min(best(i + x, max(m, x)) for x in range(1, 2 * m + 1))

        return best(0, 1)
```

时间为 O(n³)，辅助空间为 O(n²)。

## 边界与验证

若两倍 M 足以拿走所有剩余堆，因石子数均为正，直接全部取走最优。

本地通过 2 组公开输入和 70 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

极小化极大 · 数组 · 数学 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
