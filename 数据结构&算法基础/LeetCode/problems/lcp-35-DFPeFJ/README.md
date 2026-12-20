# LCP 35. 电动车游城市

[力扣中国站原题](https://leetcode.cn/problems/DFPeFJ/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCP.md)

给出城市间距离、每个城市的充电耗时及电池容量，从零电量出发求到达目标的最短时间。

## 把城市和剩余电量一起作为最短路状态

从城市、电量组成的状态可以原地增加一格电，也可以在电量足够时沿道路行驶。对这两类非负耗时的转移使用 Dijkstra 算法。

## 为什么成立

充任意整数格电都可以拆成多次单格转移。每条可行出行计划都能映射到状态图上的路径，反过来也成立。终点首次有效出堆就得到最短时间，无需指定剩余电量。C 为容量。

## Python 3 实现

```python
from heapq import heappop, heappush


class Solution:
    def electricCarPlan(self, paths, cnt, start, end, charge):
        graph = [[] for _ in charge]
        for a, b, dist in paths:
            graph[a].append((b, dist))
            graph[b].append((a, dist))
        best = [[float("inf")] * (cnt + 1) for _ in charge]
        best[start][0] = 0
        heap = [(0, start, 0)]
        while heap:
            time, city, fuel = heappop(heap)
            if time != best[city][fuel]:
                continue
            if city == end:
                return time
            extra = time + charge[city]
            if fuel < cnt and extra < best[city][fuel + 1]:
                best[city][fuel + 1] = extra
                heappush(heap, (extra, city, fuel + 1))
            for other, dist in graph[city]:
                remaining = fuel - dist
                if remaining >= 0 and time + dist < best[other][remaining]:
                    best[other][remaining] = time + dist
                    heappush(heap, (time + dist, other, remaining))
        return -1
```

时间为 O((n+m)C log((n+m)C))，辅助空间为 O((n+m)C) 上界。

## 边界与验证

同一城市更早到达却电量更低，后续仍可能较慢，因此不能只按城市去重。起点等于终点时无需充电。

本地通过 2 组公开输入和 240 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

图 · 最短路 · 堆（优先队列）

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
