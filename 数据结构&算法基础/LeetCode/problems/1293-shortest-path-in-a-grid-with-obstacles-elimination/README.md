# 1293. 网格中的最短路径

[力扣中国站原题](https://leetcode.cn/problems/shortest-path-in-a-grid-with-obstacles-elimination/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1201-1300.md)

从左上到右下走四邻格，允许消除至多 k 个障碍，求最少步数。

## 分层搜索并只保留更充足的消障额度

队列按距离分层。每格只在新路径剩余额度高于之前所有到达方式时入队。若额度足以消除一条只向右或向下走的路径的全部中间格，直接返回曼哈顿距离。

## 为什么成立

更早到达同一格且剩余次数不低的状态，可以照搬后来状态的全部剩余路线而不会更差。按层扫描确保比较的既有状态都不比新路径更远。

## Python 3 实现

```python
class Solution:
    def shortestPath(self, grid, k):
        m, n = len(grid), len(grid[0])
        if k >= m + n - 3:
            return m + n - 2
        best = [[-1] * n for _ in grid]
        best[0][0] = k
        q = [(0, 0, k)]
        dist = 0
        while q:
            nxt = []
            for x, y, left in q:
                if x == m - 1 and y == n - 1:
                    return dist
                for a, b in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                    if 0 <= a < m and 0 <= b < n:
                        v = left - grid[a][b]
                        if v > best[a][b]:
                            best[a][b] = v
                            nxt.append((a, b, v))
            q = nxt
            dist += 1
        return -1
```

时间为 O(mnk)，辅助空间为 访问表 O(mn)，含队列的保守上界 O(mnk)。

## 边界与验证

起终点保证无障碍。访问表初始化为负一，恰好用完消障次数时仍能进入未访问格。

本地通过 2 组公开输入和 68 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

广度优先搜索 · 数组 · 矩阵

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
