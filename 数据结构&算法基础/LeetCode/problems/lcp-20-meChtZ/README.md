# LCP 20. 快速公交

[力扣中国站原题](https://leetcode.cn/problems/meChtZ/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCP.md)

步行可以前进或后退，公交将当前站号乘以固定倍数。求从 0 到目标的最少耗时。

## 倒推最后一次乘车前所在的站点

先用全程步行作为上界。枚举末班车的倍数 b，将目标 x 写成 qb+r。可以从 q 乘车后向前走 r 步，也可以从 q+1 乘车后向后走 b−r 步。缓存各个目标的最短耗时。

## 为什么成立

若末次乘车点比 q 更小，先多走一步再乘车，就少走 b 步同向的路。大于 q+1 的情况同理。故只需考虑上下两个相邻整数。m 是公交数量。

## Python 3 实现

```python
from functools import cache


class Solution:
    def busRapidTransit(
        self, target: int, inc: int, dec: int, jump: list[int], cost: list[int]
    ) -> int:
        buses = list(zip(jump, cost))

        @cache
        def travel(x):
            if x <= 1:
                return x * inc
            best = x * inc
            for scale, fee in buses:
                q, r = divmod(x, scale)
                if q:
                    best = min(best, travel(q) + fee + r * inc)
                if r:
                    best = min(best, travel(q + 1) + fee + (scale - r) * dec)
            return best

        return travel(target) % 1000000007
```

时间为 O(mS)，S 为实际访问的站点数，辅助空间为 O(S + m)。

## 边界与验证

目标为 1 时直接步行，避免向上取整后回到自身。比较过程中必须使用完整耗时，只在求得最优值之后取模。

本地通过 2 组公开输入和 240 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

记忆化 · 数组 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
