# 1155. 掷骰子等于目标和的方法数

[力扣中国站原题](https://leetcode.cn/problems/number-of-dice-rolls-with-target-sum/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1101-1200.md)

每个骰子可掷出一到 k，求 n 个骰子的点数和为 T 的有序方案数。

## 滑动求和优化骰子点数递推

逐个加入骰子。新和为 x 时，旧和只能落在 x−k 到 x−1 之间，用滑动窗口每次加入一项、移除一项。

## 为什么成立

按最后一个骰子的点数分组，前一层对应和的方案数之和正是所求。相邻目标间仅有首尾元素不同，不必每次重算整个区间。

## Python 3 实现

```python
class Solution:
    def numRollsToTarget(self, n, k, target):
        if target < n or target > n * k:
            return 0
        dp = [1] + [0] * target
        mod = 10**9 + 7
        for i in range(1, n + 1):
            row = [0] * (target + 1)
            total = 0
            for x in range(i, min(i * k, target) + 1):
                total += dp[x - 1]
                if x > k:
                    total -= dp[x - k - 1]
                row[x] = total % mod
            dp = row
        return dp[target]
```

时间为 O(nT)，辅助空间为 O(T)。

## 边界与验证

无骰子时总和零有一种方案。目标小于 n 或大于 nk 时不可能达到。

本地通过 3 组公开输入和 70 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
