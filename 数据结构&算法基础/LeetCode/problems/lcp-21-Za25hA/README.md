# LCP 21. 追逐游戏

[力扣中国站原题](https://leetcode.cn/problems/Za25hA/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCP.md)

在点数与边数相等的连通无向图上，一方先动追赶，另一方后动逃跑，求最优对抗回合数。

## 剥去叶子识别唯一环，比较双方到达时间

从两个起点分别做广度优先搜索。反复去掉度为一的点，剩余部分就是唯一环。逃跑者到某点的距离若比追赶者至少短两步，就可以安全占据该点。

## 为什么成立

沿逃跑者到安全点的最短路，距离优势不会低于终点处的优势。若可安全进入至少四个点的环，后手总能避免下一轮被抓。否则可利用的部分为树枝或三角形，先手沿唯一通路压缩活动范围，三角形内任意两点相邻。最晚能拖到先手到达最远安全点。

## Python 3 实现

```python
from collections import deque


class Solution:
    def chaseGame(self, edges: list[list[int]], startA: int, startB: int) -> int:
        n = len(edges)
        graph = [[] for _ in range(n + 1)]
        for x, y in edges:
            graph[x].append(y)
            graph[y].append(x)
        if startB in graph[startA]:
            return 1

        def distances(start):
            steps = [-1] * (n + 1)
            steps[start] = 0
            queue = deque([start])
            while queue:
                v = queue.popleft()
                for u in graph[v]:
                    if steps[u] == -1:
                        steps[u] = steps[v] + 1
                        queue.append(u)
            return steps

        a, b = distances(startA), distances(startB)
        degree = list(map(len, graph))
        queue = deque(i for i in range(1, n + 1) if degree[i] == 1)
        while queue:
            v = queue.popleft()
            for u in graph[v]:
                if degree[u] > 1:
                    degree[u] -= 1
                    if degree[u] == 1:
                        queue.append(u)
        long_cycle = sum(x > 1 for x in degree) > 3
        best = 1
        for v in range(1, n + 1):
            if a[v] > b[v] + 1:
                if long_cycle and degree[v] > 1:
                    return -1
                best = max(best, a[v])
        return best
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

双方初始相邻时先手一回合结束。只提前一步到环上，下一回合先手在后手行动前就能追到。

本地通过 2 组公开输入和 4866 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

深度优先搜索 · 广度优先搜索 · 图 · 拓扑排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
