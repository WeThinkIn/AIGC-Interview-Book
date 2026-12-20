# 1334. 阈值距离内邻居最少的城市

[力扣中国站原题](https://leetcode.cn/problems/find-the-city-with-the-smallest-number-of-neighbors-at-a-threshold-distance/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1301-1400.md)

找出最短距离在阈值内的邻居最少的城市，同数选编号最大者。

## 倒序枚举起点并截断最短路搜索

每次运行限制距离的 Dijkstra，将城市按编号从大到小作为起点。确定的点数达到已有最好值就停止本轮。

## 为什么成立

边权为正，超出阈值的路径不能再回到阈值内。弹出的有效顶点数量只增不减，达到当前最少数量后即使打平也会因编号更小而落选。

## Python 3 实现

```python
from heapq import heappop, heappush


class Solution:
    def findTheCity(self, n, edges, distanceThreshold):
        graph = [[] for _ in range(n)]
        for a, b, w in edges:
            if w <= distanceThreshold:
                graph[a].append((b, w))
                graph[b].append((a, w))
        best = n + 1
        ans = n - 1
        for start in range(n - 1, -1, -1):
            dist = [distanceThreshold + 1] * n
            dist[start] = 0
            q = [(0, start)]
            count = 0
            while q and count < best:
                cost, u = heappop(q)
                if cost != dist[u]:
                    continue
                count += 1
                for v, w in graph[u]:
                    nd = cost + w
                    if nd < dist[v]:
                        dist[v] = nd
                        heappush(q, (nd, v))
            if count < best:
                best, ans = count, start
        return ans
```

时间为 O(n(n+e) log n)，辅助空间为 O(n+e)。

## 边界与验证

每个起点都把自己算一次，统一多一不会改变比较。无邻居时会保留编号最大的孤立城市。

本地通过 2 组公开输入和 84 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

图 · 动态规划 · 最短路 · Dijkstra 算法

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
