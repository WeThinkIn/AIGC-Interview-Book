# 1039. 多边形三角剖分的最低得分

[力扣中国站原题](https://leetcode.cn/problems/minimum-score-triangulation-of-polygon/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1001-1100.md)

将凸多边形剖分成三角形，使各三角形顶点权值乘积的总和最小。

## 枚举与固定边相邻的三角形

状态记录连续顶点区间的最小分数，以区间两端的连线为底边，枚举第三个顶点，组合两个更小区间的答案。

## 为什么成立

每种剖分都恰有一个三角形与底边相邻。它将剩余部分分为互不相交的两块，两块可独立选择最优剖分。

## Python 3 实现

```python
class Solution:
    def minScoreTriangulation(self, values):
        n = len(values)
        dp = [[0] * n for _ in values]
        for i in range(n - 3, -1, -1):
            for j in range(i + 2, n):
                factor = values[i] * values[j]
                dp[i][j] = min(
                    dp[i][k] + dp[k][j] + factor * values[k] for k in range(i + 1, j)
                )
        return dp[0][-1]
```

时间为 O(n³)，辅助空间为 O(n²)。

## 边界与验证

只有两个顶点的区间没有三角形，贡献为零。按左端递减、右端递增填表，保证依赖已就绪。

本地通过 3 组公开输入和 72 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 动态规划 · 多边形 · 三角剖分

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
