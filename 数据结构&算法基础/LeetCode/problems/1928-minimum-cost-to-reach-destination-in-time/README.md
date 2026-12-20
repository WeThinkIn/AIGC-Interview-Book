# 1928. 规定时间内到达终点的最小花费

[力扣中国站原题](https://leetcode.cn/problems/minimum-cost-to-reach-destination-in-time/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1901-2000.md)

有通行费的城市间道路耗时不同，求在限定时间内从起点到终点的最低总费。

## 按累计费用取最小状态并剔除更慢的到达方式

小根堆以累计费用为第一关键字，保存到达城市的耗时。每次只扩展比已出堆记录更快的到达方式，并将时间上限加一作为初始门槛。

## 为什么成立

此前出堆的费用不高于当前。如果此前还更快或同样快，任何后续路线都可由旧状态以不更高的费用完成。保留速度有改进的状态不会漏解，首个可行终点就是最低费用。

## Python 3 实现

```python
from heapq import heappush, heappop


class Solution:
    def minCost(self, maxTime, edges, passingFees):
        n = len(passingFees)
        adj = [[] for _ in range(n)]
        for x, y, t in edges:
            adj[x].append((y, t))
            adj[y].append((x, t))
        heap = [(passingFees[0], 0, 0)]
        fastest = [maxTime + 1] * n
        while heap:
            cost, time, u = heappop(heap)
            if time >= fastest[u]:
                continue
            if u == n - 1:
                return cost
            fastest[u] = time
            for v, t in adj[u]:
                if time + t < fastest[v]:
                    heappush(heap, (cost + passingFees[v], time + t, v))
        return -1
```

时间为 O(Tm log(Tm+1)+n)，T 为时间上限，m 为边数，辅助空间为 O(n+Tm) 最坏。

## 边界与验证

起点和终点都要收费。达到时间上限仍合法，重复道路可以保留。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

图 · 数组 · 动态规划 · Dijkstra 算法

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
