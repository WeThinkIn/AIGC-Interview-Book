# 2373. 矩阵中的局部最大值

[力扣中国站原题](https://leetcode.cn/problems/largest-local-values-in-a-matrix/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2301-2400.md)

对方阵的每个三乘三连续区域求最大值，按对应左上角位置生成新矩阵。

## 先取三行的列最大值，再横向合并

每次取三条相邻行并逐列求最大值。再在压缩后的一行上逐个取相邻三列最大值，生成输出的一整行。

## 为什么成立

一个三乘三区域可以按列拆成三个没有交集的三元素组，三个列最大值的最大者就是区域最大值。相邻区域还能复用重复的列。

## Python 3 实现

```python
class Solution:
    def largestLocal(self, grid):
        n = len(grid)
        out = []
        for i in range(n - 2):
            columns = list(map(max, grid[i], grid[i + 1], grid[i + 2]))
            out.append(
                [max(columns[j], columns[j + 1], columns[j + 2]) for j in range(n - 2)]
            )
        return out
```

时间为 O(n²)，辅助空间为 O(n)，不含返回矩阵。

## 边界与验证

边长为三时结果只有一个格子。原矩阵最后两行和两列不能作为区域起点。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 矩阵

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
