# 576. 出界的路径数

[力扣中国站原题](https://leetcode.cn/problems/out-of-boundary-paths/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0501-0600.md)

[本题判题记录](https://leetcode.cn/problems/out-of-boundary-paths/submissions/764148441/)已核对 94/94 个用例。运行时间 35 ms，击败 **91.67%**，内存 27.1 MB，击败 32.29%。 [查看同语言对比](../../官方判题.md)

统计在最多 K 步内首次走出网格的路径数。

## 按坐标和剩余步数记忆化

从当前位置枚举下一步的四个方向，缓存相同坐标和剩余步数的结果。剩余步数连最近边界外都到不了时直接返回零。

## 为什么成立

任一路径有唯一的第一步，各方向的方案可以相加。第一次越界就结束计数，越界后的不同走法不会再被重复计算。

## Python 3 实现

```python
from functools import cache


class Solution:
    def findPaths(self, m, n, maxMove, startRow, startColumn):
        mod = 10**9 + 7

        @cache
        def paths(x, y, left):
            if x < 0 or x >= m or y < 0 or y >= n:
                return 1
            if left <= min(x, m - 1 - x, y, n - 1 - y):
                return 0
            rest = left - 1
            return (
                paths(x + 1, y, rest)
                + paths(x - 1, y, rest)
                + paths(x, y + 1, rest)
                + paths(x, y - 1, rest)
            ) % mod

        return paths(startRow, startColumn, maxMove)
```

时间为 O(mnK)，K 为允许步数，辅助空间为 O(mnK)。

## 边界与验证

先判断越界再判断步数，恰好耗尽最后一步出界仍要计入。

本地通过 2 组公开输入和 50 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
