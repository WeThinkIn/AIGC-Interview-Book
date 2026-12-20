# 931. 下降路径最小和

[力扣中国站原题](https://leetcode.cn/problems/minimum-falling-path-sum/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0901-1000.md)

从第一行任意列出发，每次向下一行直走或斜走一步，求最小路径和。

## 逐行滚动并在边界补无穷大

保存上一行各终点的最小和。本行每格取上一行相邻三列的最小值，加上自身权重。

## 为什么成立

到达一格的最后一步只有三个可能来源，更早的走法对后续没有额外影响。逐层取最小即可得到最优前缀。

## Python 3 实现

```python
class Solution:
    def minFallingPathSum(self, matrix):
        n = len(matrix)
        dp = [float("inf")] + matrix[0] + [float("inf")]
        for row in matrix[1:]:
            dp = (
                [float("inf")]
                + [x + min(dp[i], dp[i + 1], dp[i + 2]) for i, x in enumerate(row)]
                + [float("inf")]
            )
        return min(dp)
```

时间为 O(n²)，辅助空间为 O(n)。

## 边界与验证

两侧哨兵杜绝从矩阵外进入。所有权值都为负数时也适用。

本地通过 2 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 动态规划 · 矩阵

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
