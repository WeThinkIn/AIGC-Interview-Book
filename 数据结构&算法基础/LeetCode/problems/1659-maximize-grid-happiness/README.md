# 1659. 最大化网格幸福感

[力扣中国站原题](https://leetcode.cn/problems/maximize-grid-happiness/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1601-1700.md)

在给定网格内选择放置内向和外向居民的数量与位置，最大化考虑邻居影响后的总幸福感。

## 三进制轮廓记录最近一行的邻居

按行逐格决定留空或安排哪一类人，以三进制编码最近 w 个位置。每次只结算当前人的基础收益和与上方、左方邻居共同产生的变化。

## 为什么成立

每条相邻边都在后放置的端点被处理时恰好计一次。同类内向居民的联合变化是负六十，混合为负十，外向一对为正四十。历史更早的居民不会接触未处理位置，因此可由轮廓和剩余人数完整描述。

## Python 3 实现

```python
from functools import lru_cache


class Solution:
    def getMaxGridHappiness(self, m, n, introvertsCount, extrovertsCount):
        if m < n:
            m, n = n, m
        size = 3**n
        high = size // 3
        impact = ((0, 0, 0), (0, -60, -10), (0, -10, 40))

        @lru_cache(None)
        def best(i, mask, a, b):
            if i == m * n or not (a or b):
                return 0
            top = mask // high
            left = mask % 3 if i % n else 0
            base = mask * 3 % size
            ans = best(i + 1, base, a, b)
            if a:
                ans = max(
                    ans,
                    120
                    + impact[1][top]
                    + impact[1][left]
                    + best(i + 1, base + 1, a - 1, b),
                )
            if b:
                ans = max(
                    ans,
                    40
                    + impact[2][top]
                    + impact[2][left]
                    + best(i + 1, base + 2, a, b - 1),
                )
            return ans

        return best(0, 0, introvertsCount, extrovertsCount)
```

时间为 O(mn·3ʷ·(I+1)(E+1))，w 为较短边，I 和 E 为人数上限，辅助空间为 O(mn·3ʷ·(I+1)(E+1))。

## 边界与验证

每行第一格没有左邻。每个位置都能留空，不能强迫所有人入住。

本地通过 3 组公开输入和 66 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 记忆化 · 动态规划 · 位掩码

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
