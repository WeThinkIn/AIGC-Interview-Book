# 1254. 统计封闭岛屿的数目

[力扣中国站原题](https://leetcode.cn/problems/number-of-closed-islands/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1201-1300.md)

零代表陆地，一代表水，统计上下左右被水包围且不与边界相连的岛屿数量。

## 逐个标记零格分量并检查是否触边

每遇到一个未处理的零格，就用队列遍历它的整座岛，访问时原地置一，同时记录是否有格子接触矩阵边界。

## 为什么成立

四连通分量恰好对应一座岛。没有边界格时，所有通往外部的方向均被水隔开，这座岛才是封闭岛。

## Python 3 实现

```python
class Solution:
    def closedIsland(self, grid):
        m, n = len(grid), len(grid[0])
        ans = 0
        for i in range(m):
            for j in range(n):
                if grid[i][j]:
                    continue
                grid[i][j] = 1
                q = [(i, j)]
                closed = True
                for x, y in q:
                    if x in (0, m - 1) or y in (0, n - 1):
                        closed = False
                    for a, b in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
                        if 0 <= a < m and 0 <= b < n and not grid[a][b]:
                            grid[a][b] = 1
                            q.append((a, b))
                ans += closed
        return ans
```

时间为 O(mn)，辅助空间为 O(mn)。

## 边界与验证

发现接触边界也要把分量遍历完，避免剩余格子被重复计为新岛。

本地通过 3 组公开输入和 68 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

深度优先搜索 · 广度优先搜索 · 并查集 · 数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
