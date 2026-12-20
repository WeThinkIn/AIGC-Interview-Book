# 2258. 逃离火灾

[力扣中国站原题](https://leetcode.cn/problems/escape-the-spreading-fire/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2201-2300.md)

火每分钟在人移动后扩散一次，只有安全屋允许同时抵达，求出发前最长可以等待多久。

## 两次广搜后比较安全屋与相邻格的到达时间

分别从起点和所有火源广搜，求人与火各自的最早到达时间。终点时间差是等待上界。检查是否有某条最短路径的倒数第二格能在人到达后才着火，有则取上界，否则少等一分钟。

## 为什么成立

任一路径上，火到下一格的时间至多比到当前格晚一分钟，人与火的时间余量沿路不会增加。若倒数第二格严格安全，则此前各格也严格安全。要等满上界必须走最短路，若做不到，少等一分钟可让任意最短路全程严格领先。

## Python 3 实现

```python
class Solution:
    def maximumMinutes(self, grid):
        m, n = len(grid), len(grid[0])
        inf = m * n + 1
        fire = [[inf] * n for _ in range(m)]
        person = [[inf] * n for _ in range(m)]
        sources = []
        for i, row in enumerate(grid):
            for j, x in enumerate(row):
                if x == 1:
                    fire[i][j] = 0
                    sources.append((i, j))

        def bfs(d, q):
            for i, j in q:
                step = d[i][j] + 1
                for a, b in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
                    if 0 <= a < m and 0 <= b < n and grid[a][b] == 0 and d[a][b] == inf:
                        d[a][b] = step
                        q.append((a, b))

        person[0][0] = 0
        bfs(person, [(0, 0)])
        t = person[-1][-1]
        if t == inf:
            return -1
        bfs(fire, sources)
        f = fire[-1][-1]
        if f == inf:
            return 10**9
        if f < t:
            return -1
        gap = f - t
        for i, j in ((m - 2, n - 1), (m - 1, n - 2)):
            if person[i][j] == t - 1 and fire[i][j] > f - 1:
                return gap
        return gap - 1
```

时间为 O(mn)，辅助空间为 O(mn)。

## 边界与验证

人无法到达或火更早到达时返回负一。只有人能到终点时可以无限等待。时间差为零且无安全入口时同样返回负一。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

广度优先搜索 · 数组 · 二分查找 · 矩阵

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
