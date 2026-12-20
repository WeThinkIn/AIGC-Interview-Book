# 2318. 不同骰子序列的数目

[力扣中国站原题](https://leetcode.cn/problems/number-of-distinct-roll-sequences/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2301-2400.md)

相邻的两次点数必须互质，且任意三次内不能有重复点数，求长度为 n 的合法序列数。

## 只保留末尾两次骰子点数

列出所有互质且不同的有序点数对，预先找出每个点数对能接在哪些合法对后面。初始每个二元组有一种，之后滚动累加前驱方案数。

## 为什么成立

新增点数能否使用只由前两次点数决定。相邻互质与不重复已经由目标对保证，再排除与倒数第二个旧点相同的情况，就覆盖了所有限制。

## Python 3 实现

```python
from math import gcd


class Solution:
    def distinctSequences(self, n):
        if n == 1:
            return 6
        pairs = [
            (i, j)
            for i in range(1, 7)
            for j in range(1, 7)
            if i != j and gcd(i, j) == 1
        ]
        before = [
            [p for p, (a, b) in enumerate(pairs) if b == x and a != y] for x, y in pairs
        ]
        dp = [1] * len(pairs)
        for _ in range(2, n):
            dp = [sum(dp[j] for j in indices) % 1000000007 for indices in before]
        return sum(dp) % 1000000007
```

时间为 O(n)，骰面数固定为六，辅助空间为 O(1)。

## 边界与验证

长度一时可任取六个点数，长度二时直接统计合法有序对。每一轮取模避免整数过大。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

记忆化 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
