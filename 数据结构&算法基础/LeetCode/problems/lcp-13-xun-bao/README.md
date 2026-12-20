# LCP 13. 寻宝

[力扣中国站原题](https://leetcode.cn/problems/xun-bao/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCP.md)

在有墙的迷宫里一次只能搬一块石头，需要激活全部机关后到达宝藏。

## 把取石路径压缩成机关之间的代价

从起点及每个机关做广度优先搜索，保留到各石堆及终点的距离。从已激活的机关到下一个机关必须重新取石，枚举石堆求两段距离之和的最小值。再用已激活集合和最后一个机关作为动态规划状态。

## 为什么成立

每次放下石头后都回到空手状态。指定激活次序后，各段能独立取最短路径，最后一个机关到终点无需再取石。枚举集合转移覆盖了全部次序。k 是机关数，s 为石堆数，h、w 为网格尺寸。

## Python 3 实现

```python
from collections import deque


class Solution:
    def minimalSteps(self, maze: list[str]) -> int:
        h, w = len(maze), len(maze[0])
        k = w + 2
        grid = "#" * k + "".join("#" + row + "#" for row in maze) + "#" * k
        start, finish = grid.index("S"), grid.index("T")
        switches = [i for i, ch in enumerate(grid) if ch == "M"]
        stones = [i for i, ch in enumerate(grid) if ch == "O"]
        inf = 10**9

        def bfs(origin):
            dist = [inf] * len(grid)
            dist[origin] = 0
            queue = deque([origin])
            while queue:
                u = queue.popleft()
                for v in (u - 1, u + 1, u - k, u + k):
                    if dist[v] == inf and grid[v] != "#":
                        dist[v] = dist[u] + 1
                        queue.append(v)
            return dist

        from_start = bfs(start)
        if from_start[finish] == inf:
            return -1
        if not switches:
            return from_start[finish]
        if not any(from_start[u] < inf for u in stones) or any(
            from_start[u] == inf for u in switches
        ):
            return -1
        n = len(switches)
        distances, last = [], []
        for pos in switches + [start]:
            dist = from_start if pos == start else bfs(pos)
            distances.append([dist[u] for u in stones])
            last.append(dist[finish])
        cost = [
            [min(a + b for a, b in zip(x, y)) for y in distances[:n]] for x in distances
        ]
        limit = 1 << n
        dp = [[inf] * n for _ in range(limit)]
        for i in range(n):
            dp[1 << i][i] = cost[n][i]
        for mask in range(1, limit - 1):
            left = mask
            row = dp[mask]
            while left:
                bit = left & -left
                left ^= bit
                i = bit.bit_length() - 1
                base, travel = row[i], cost[i]
                pending = limit - 1 - mask
                while pending:
                    take = pending & -pending
                    pending ^= take
                    j = take.bit_length() - 1
                    nxt = dp[mask | take]
                    value = base + travel[j]
                    if value < nxt[j]:
                        nxt[j] = value
        return min(dp[-1][i] + last[i] for i in range(n))
```

时间为 O((k+1)hw + (k+1)²s + k²·2ᵏ)，辅助空间为 O(hw + ks + k·2ᵏ)。

## 边界与验证

没有机关时直接走向终点。若有机关，起点必须与所有机关、终点以及至少一个石堆在同一连通块中。

本地通过 3 组公开输入和 240 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 广度优先搜索 · 数组 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
