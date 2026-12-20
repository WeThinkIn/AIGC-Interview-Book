# 1937. 扣分后的最大得分

[力扣中国站原题](https://leetcode.cn/problems/maximum-number-of-points-with-cost/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1901-2000.md)

每行选择一个格子得分，相邻两行所选列的差距会扣分，求最大总得分。

## 左右两遍传播扣除列距离后的最高分

保存上一行以每列为终点的最高分。先向右传播相邻位置得分减一的候选，再向左传播，最后加上本行各格得分。

## 为什么成立

从任一列移到另一列的扣分等于两列之间的步数。单向扫描恰好汇总从对应一侧到达的最大值，反向扫描补齐另一侧。折返只会多扣分，不会产生虚假的更优值。

## Python 3 实现

```python
class Solution:
    def maxPoints(self, points):
        dp = points[0].copy()
        for i in range(1, len(points)):
            row = points[i]
            for j in range(1, len(row)):
                if dp[j - 1] - 1 > dp[j]:
                    dp[j] = dp[j - 1] - 1
            for j in range(len(row) - 2, -1, -1):
                if dp[j + 1] - 1 > dp[j]:
                    dp[j] = dp[j + 1] - 1
            for j, x in enumerate(row):
                dp[j] += x
        return max(dp)
```

时间为 O(mn)，辅助空间为 O(n)。

## 边界与验证

第一行没有移动扣分，只有一列时只需逐行累计。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 动态规划 · 矩阵

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
