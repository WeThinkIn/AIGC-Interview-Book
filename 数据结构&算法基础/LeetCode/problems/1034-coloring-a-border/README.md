# 1034. 边界着色

[力扣中国站原题](https://leetcode.cn/problems/coloring-a-border/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1001-1100.md)

把给定位置所属同色连通分量的边界改为指定颜色，内部与其他分量保持不变。

## 先识别同色连通分量的边界，再统一上色

从指定位置出发只访问同色四邻格。若某个方向越界或颜色不同就标记为边界，遍历完成后一次性改色。

## 为什么成立

相邻同色格一定属于该分量，因此四个方向都在界内且同色的格子恰好是内部。延迟写入使判断始终基于原始颜色。

## Python 3 实现

```python
class Solution:
    def colorBorder(self, grid, row, col, color):
        m, n = len(grid), len(grid[0])
        old = grid[row][col]
        if old == color:
            return grid
        seen = {(row, col)}
        q = [(row, col)]
        border = []
        for i, j in q:
            on = False
            for x, y in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
                if not (0 <= x < m and 0 <= y < n) or grid[x][y] != old:
                    on = True
                elif (x, y) not in seen:
                    seen.add((x, y))
                    q.append((x, y))
            if on:
                border.append((i, j))
        for i, j in border:
            grid[i][j] = color
        return grid
```

时间为 O(mn)，辅助空间为 O(mn)。

## 边界与验证

新旧颜色相同时直接返回。单个孤立格属于边界，斜向接触不构成连通。

本地通过 3 组公开输入和 72 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

深度优先搜索 · 广度优先搜索 · 数组 · 矩阵

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
