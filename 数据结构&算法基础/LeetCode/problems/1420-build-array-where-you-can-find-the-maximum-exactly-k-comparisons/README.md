# 1420. 生成数组

[力扣中国站原题](https://leetcode.cn/problems/build-array-where-you-can-find-the-maximum-exactly-k-comparisons/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1401-1500.md)

统计由 1 到 m 的整数构成的长度 n 数组，其中从左到右恰好 k 次刷新最大值。

## 按当前最大值和刷新次数做前缀和转移

记录每个刷新次数和最终最大值的方案数。最大值 v 保持不变时有 v 种追加方式，刷新到 v 时累计之前所有更小最大值的方案。

## 为什么成立

追加元素要么不超过旧最大值，要么恰好成为新最大值，两类互斥且完整。前缀和能一次得到第二类总量，倒序更新次数避免使用本轮新状态。

## Python 3 实现

```python
class Solution:
    def numOfArrays(self, n, m, k):
        if not 1 <= k <= min(n, m):
            return 0
        mod = 1000000007
        dp = [[0] * (m + 1) for _ in range(k + 1)]
        dp[0][0] = 1
        for length in range(1, n + 1):
            for cost in range(min(length, k), 0, -1):
                row, prev = dp[cost], dp[cost - 1]
                pref = 0
                for v in range(1, m + 1):
                    pref += prev[v - 1]
                    row[v] = (row[v] * v + pref) % mod
            dp[0][0] = 0
        return sum(dp[k]) % mod
```

时间为 O(nmk)，辅助空间为 O(mk)。

## 边界与验证

只有空数组的刷新次数为零。首项必触发一次刷新，刷新次数也不会超过不同可用数值的个数。

本地通过 3 组公开输入和 82 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

动态规划 · 前缀和

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
