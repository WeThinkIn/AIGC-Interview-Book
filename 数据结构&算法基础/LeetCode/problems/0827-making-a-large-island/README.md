# 827. 最大人工岛

[力扣中国站原题](https://leetcode.cn/problems/making-a-large-island/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0801-0900.md)

最多把一个零格改为一，求四向连通区域的最大可能面积。

## 先标记岛屿，再枚举一格连接的分量

先把每个岛屿的格子改成独立编号，按编号保存面积。再检查每个零格，汇总四周不同编号对应的面积并加上自身。

## 为什么成立

新增格子只能连接直接相邻的原分量，且所有相邻分量都会被连到一起。对编号去重后，每个分量的面积就只计算一次。

## Python 3 实现

```python
class Solution:
    def largestIsland(self, grid):
        n = len(grid)
        area = [0, 0]
        for i, row in enumerate(grid):
            for j, x in enumerate(row):
                if x != 1:
                    continue
                label = len(area)
                grid[i][j] = label
                cells = [(i, j)]
                for a, b in cells:
                    for u, v in ((a + 1, b), (a - 1, b), (a, b + 1), (a, b - 1)):
                        if 0 <= u < n and 0 <= v < n and grid[u][v] == 1:
                            grid[u][v] = label
                            cells.append((u, v))
                area.append(len(cells))
        best = max(area)
        for i, row in enumerate(grid):
            for j, x in enumerate(row):
                if x != 0:
                    continue
                near = {
                    grid[a][b]
                    for a, b in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1))
                    if 0 <= a < n and 0 <= b < n
                }
                best = max(best, 1 + sum(area[t] for t in near))
        return best
```

时间为 O(n²)，辅助空间为 O(n²)。

## 边界与验证

用原有最大面积初始化，保证全陆地时有答案。算法在输入矩阵上写入分量编号。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

深度优先搜索 · 广度优先搜索 · 并查集 · 数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
