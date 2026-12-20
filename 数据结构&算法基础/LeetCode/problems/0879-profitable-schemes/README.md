# 879. 盈利计划

[力扣中国站原题](https://leetcode.cn/problems/profitable-schemes/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0801-0900.md)

给定各项所需人数与收益，统计人数不超上限且达到收益下界的选择方案数。

## 按人员上限与最低收益做零一背包

每个状态表示人员容量不超过指定值且收益至少为指定值的方案数。加入一个项目后，考虑不选它，或扣掉人数和收益后选它。

## 为什么成立

两类方案由是否含当前项目唯一划分。选中后若收益已经足够，剩余要求降为零。人员容量倒序更新保证每个项目最多可选一次。

## Python 3 实现

```python
class Solution:
    def profitableSchemes(self, n, minProfit, group, profit):
        mod = 10**9 + 7
        dp = [[0] * (minProfit + 1) for _ in range(n + 1)]
        for row in dp:
            row[0] = 1
        for cost, gain in zip(group, profit):
            for capacity in range(n, cost - 1, -1):
                row, prev = dp[capacity], dp[capacity - cost]
                for p in range(minProfit + 1):
                    row[p] = (row[p] + prev[max(0, p - gain)]) % mod
        return dp[n][minProfit]
```

时间为 O(mn(P+1))，m 为项目数，P 为收益门槛，辅助空间为 O(n(P+1))。

## 边界与验证

每种容量下都有一个收益至少为零的空方案，因此初始列全为一，最终无需再对人数求和。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 动态规划 · 背包问题 · 0-1 背包

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
