# 463. 岛屿的周长

[力扣中国站原题](https://leetcode.cn/problems/island-perimeter/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0401-0500.md)

[本题判题记录](https://leetcode.cn/problems/island-perimeter/submissions/764050844/)已核对 5834/5834 个用例。运行时间 24 ms，击败 **92.26%**，内存 19.2 MB，击败 84.51%。 [查看同语言对比](../../官方判题.md)

给定由陆地与水组成的格子地图，求岛屿的周长。

## 每条相邻公共边扣除两次

遇到陆地先计入单位方格的四条边，再检查左侧和上方的陆地，每发现一处相邻就减去二。

## 为什么成立

两块陆地的共享边在四边总和中被两次计入，实际周长中不应出现。只检查左、上两个方向恰好枚举每对相邻陆地一次。

## Python 3 实现

```python
class Solution:
    def islandPerimeter(self, grid):
        perimeter = 0
        for i, row in enumerate(grid):
            for j, x in enumerate(row):
                if x:
                    perimeter += 4
                    if i and grid[i - 1][j]:
                        perimeter -= 2
                    if j and row[j - 1]:
                        perimeter -= 2
        return perimeter
```

时间为 O(mn)，辅助空间为 O(1)。

## 边界与验证

图外视为水，边缘陆地的外边需要保留。斜对角相邻不共享边。

本地通过 3 组公开输入和 65 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

深度优先搜索 · 广度优先搜索 · 数组 · 矩阵

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
