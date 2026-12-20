# 1020. 飞地的数量

[力扣中国站原题](https://leetcode.cn/problems/number-of-enclaves/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1001-1100.md)

在只能上下左右移动的网格中，统计无法走出边界的陆地格子数。

## 从边界向内消去连通陆地

先收集全部边界陆地，随后迭代访问相邻陆地，加入队列时立即把该格置零。最后求剩余格子的总和。

## 为什么成立

可走出网格的路径一定先经过边界陆地，反向搜索恰好访问所有存在此类路径的格子。其余陆地都是飞地。

## Python 3 实现

```python
class Solution:
    def numEnclaves(self, grid):
        m, n = len(grid), len(grid[0])
        q = []

        def add(i, j):
            if grid[i][j]:
                q.append((i, j))
                grid[i][j] = 0

        for i in range(m):
            add(i, 0)
            add(i, n - 1)
        for j in range(n):
            add(0, j)
            add(m - 1, j)
        for i, j in q:
            if i:
                add(i - 1, j)
            if j:
                add(i, j - 1)
            if i + 1 < m:
                add(i + 1, j)
            if j + 1 < n:
                add(i, j + 1)
        return sum(map(sum, grid))
```

时间为 O(mn)，辅助空间为 O(mn)。

## 边界与验证

原地改动网格。单行或单列时所有陆地都在边界，结果为零。

本地通过 2 组公开输入和 72 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

深度优先搜索 · 广度优先搜索 · 并查集 · 数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
