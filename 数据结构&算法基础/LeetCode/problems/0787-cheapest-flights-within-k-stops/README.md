# 787. K 站中转内最便宜的航班

[力扣中国站原题](https://leetcode.cn/problems/cheapest-flights-within-k-stops/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0701-0800.md)

最多经过 k 个中间站，求从起点到终点的最低机票总价。

## 按允许航段数逐层松弛

以起点费用为零初始化。每一轮只从上一轮的费用出发尝试多坐一段航班，更新一个独立的新数组。

## 为什么成立

允许至多 t 段时，最便宜路线要么已在 t−1 段内到达，要么有最后一段来自上一轮可达的某个城市。逐条检查最后航段就能枚举两类方案。

## Python 3 实现

```python
class Solution:
    def findCheapestPrice(self, n, flights, src, dst, k):
        inf = float("inf")
        cost = [inf] * n
        cost[src] = 0
        for _ in range(k + 1):
            nxt = cost.copy()
            improved = False
            for u, v, price in flights:
                fee = cost[u] + price
                if fee < nxt[v]:
                    nxt[v] = fee
                    improved = True
            if not improved:
                break
            cost = nxt
        return -1 if cost[dst] == inf else cost[dst]
```

时间为 O((k+1)(n+E))，E 为航班数，辅助空间为 O(n)。

## 边界与验证

中间站最多 k 个对应航段最多 k+1 段。不能在同一数组上连续更新，否则可能超出航段限制。

本地通过 3 组公开输入和 45 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

深度优先搜索 · 广度优先搜索 · 图 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
