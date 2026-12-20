# 2596. 检查骑士巡视方案

[力扣中国站原题](https://leetcode.cn/problems/check-knight-tour-configuration/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2501-2600.md)

验证网格中的访问编号是否为从左上角出发的完整骑士巡游。

## 按访问次序反查坐标并核对平方距离

建立访问次序到格子坐标的反向索引，再按编号逐一检查相邻两个坐标的平方距离。

## 为什么成立

整数坐标差的平方和为五只可能是一个方向走一格、另一个方向走两格。题目保证所有编号各出现一次，因此逐步通过即覆盖全盘。

## Python 3 实现

```python
class Solution:
    def checkValidGrid(self, grid):
        if grid[0][0] != 0:
            return False
        pos = [None] * (len(grid) ** 2)
        for i, row in enumerate(grid):
            for j, x in enumerate(row):
                pos[x] = (i, j)
        a = b = 0
        for i, j in pos:
            if (i or j) and (i - a) ** 2 + (j - b) ** 2 != 5:
                return False
            a, b = i, j
        return True
```

时间为 O(n²)，辅助空间为 O(n²)。

## 边界与验证

首先确认零号格位于左上角。题目没有要求最后一步能跳回起点。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

深度优先搜索 · 广度优先搜索 · 数组 · 矩阵

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
