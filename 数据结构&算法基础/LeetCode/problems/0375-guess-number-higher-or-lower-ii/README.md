# 375. 猜数字大小 II

[力扣中国站原题](https://leetcode.cn/problems/guess-number-higher-or-lower-ii/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0301-0400.md)

[本题判题记录](https://leetcode.cn/problems/guess-number-higher-or-lower-ii/submissions/764046333/)已核对 47/47 个用例。运行时间 1151 ms，击败 **75.70%**，内存 19.9 MB，击败 77.78%。 [查看同语言对比](../../官方判题.md)

猜错数字 x 要支付 x，求保证猜中一到 n 内任一目标所需的最少资金。

## 在每个候选区间上最小化最坏费用

按区间长度的依赖顺序填表。固定第一次猜测 x，若猜错，剩余范围变成左右两个区间之一，按其中较贵的最优策略准备资金。枚举 x 取最小值。

## 为什么成立

为了保证成功，第一次猜错后必须能处理两种回答，费用下界是 x 加两个子区间费用的较大值。在较优的第一次选择后分别执行子区间策略即可达到下界。

## Python 3 实现

```python
class Solution:
    def getMoneyAmount(self, n):
        dp = [[0] * (n + 2) for _ in range(n + 2)]
        for lo in range(n - 1, 0, -1):
            for hi in range(lo + 1, n + 1):
                best = hi + dp[lo][hi - 1]
                for x in range(lo, hi):
                    value = x + max(dp[lo][x - 1], dp[x + 1][hi])
                    if value < best:
                        best = value
                dp[lo][hi] = best
        return dp[1][n]
```

时间为 O(n³)，辅助空间为 O(n²)。

## 边界与验证

空区间和单元素区间后续都不用付费。最后猜中时没有额外支出。

本地通过 3 组公开输入和 75 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

极小化极大 · 数学 · 动态规划 · 博弈

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
