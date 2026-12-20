# 1289. 下降路径最小和  II

[力扣中国站原题](https://leetcode.cn/problems/minimum-falling-path-sum-ii/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1201-1300.md)

每行恰选一个元素，相邻行不能选择同一列，求最小总和。

## 每行维护上一行最小和次小路径和

找出上一行路径和最小值、所在列和第二小值。当前列若与最小值所在列不同就接最小值，否则接第二小值。

## 为什么成立

当前列只排除上一行的一个候选，因而按下标区分的前两小值中至少有一个可用，并且它就是最优可行前驱。

## Python 3 实现

```python
class Solution:
    def minFallingPathSum(self, grid):
        prev = grid[0]
        for r in range(1, len(grid)):
            low = second = float("inf")
            for j, x in enumerate(prev):
                if x < low:
                    second, low, pos = low, x, j
                elif x < second:
                    second = x
            prev = [x + (second if j == pos else low) for j, x in enumerate(grid[r])]
        return min(prev)
```

时间为 O(n²)，辅助空间为 O(n)。

## 边界与验证

两列拥有相同最小值时，第二小值也应等于最小值。单格矩阵不需要转移。

本地通过 2 组公开输入和 68 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 动态规划 · 矩阵

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
