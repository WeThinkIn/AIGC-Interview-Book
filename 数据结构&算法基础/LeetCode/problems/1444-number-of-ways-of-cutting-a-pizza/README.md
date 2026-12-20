# 1444. 切披萨的方案数

[力扣中国站原题](https://leetcode.cn/problems/number-of-ways-of-cutting-a-pizza/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1401-1500.md)

按规定每次切走上方或左方的部分，统计把披萨分为 k 份且每份都有苹果的方案数。

## 预处理首个苹果位置并用后缀和汇总切法

对每个以后缀矩形为剩余披萨的状态，找到最靠上的苹果行和最靠左的苹果列。横切线必须位于该行之后，竖切线必须位于该列之后，用上一层沿行列的后缀和一次计入全部合法选择。

## 为什么成立

给出的那一份有苹果当且仅当切线越过对应的首个苹果。剩余部分仍是后缀矩形，后续可行性由上一层方案数保证。按第一刀方向与位置分类没有重叠。

## Python 3 实现

```python
class Solution:
    def ways(self, pizza, k):
        m, n = len(pizza), len(pizza[0])
        mod = 1000000007
        row = [[m] * (n + 1) for _ in range(m + 1)]
        col = [[n] * (n + 1) for _ in range(m + 1)]
        for i in range(m - 1, -1, -1):
            for j in range(n - 1, -1, -1):
                if pizza[i][j] == "A":
                    row[i][j], col[i][j] = i, j
                else:
                    row[i][j] = min(row[i + 1][j], row[i][j + 1])
                    col[i][j] = min(col[i + 1][j], col[i][j + 1])
        dp = [[int(row[i][j] < m) for j in range(n)] for i in range(m)]
        for _ in range(1, k):
            down = [[0] * (n + 1) for _ in range(m + 2)]
            right = [[0] * (n + 2) for _ in range(m)]
            for i in range(m - 1, -1, -1):
                for j in range(n - 1, -1, -1):
                    down[i][j] = down[i + 1][j] + dp[i][j]
                    right[i][j] = right[i][j + 1] + dp[i][j]
            dp = [
                [
                    (down[row[i][j] + 1][j] + right[i][col[i][j] + 1]) % mod
                    for j in range(n)
                ]
                for i in range(m)
            ]
        return dp[0][0]
```

时间为 O(kmn)，辅助空间为 O(mn)。

## 边界与验证

只剩一份时有苹果才算一种。切到矩形外或矩形本身没有苹果时后缀和贡献为零。

本地通过 3 组公开输入和 82 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

记忆化 · 数组 · 动态规划 · 矩阵

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
