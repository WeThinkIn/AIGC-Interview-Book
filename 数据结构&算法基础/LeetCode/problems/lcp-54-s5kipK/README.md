# LCP 54. 夺回据点

[力扣中国站原题](https://leetcode.cn/problems/s5kipK/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCP.md)

付费选取一些据点，之后可以免费夺回相邻据点，每步都必须让未夺回部分保持连通，求最低总花费。

## 把点双连通分量缩成树，保留最贵的叶块到最后

用显式栈实现 Tarjan 算法，把图拆成点双连通分量，桥也单独构成一块。属于多个分量的点是割点。只含一个割点的分量是叶块，计算其中代价最低的非割点，求和后扣除最贵的一块。

## 为什么成立

两处未启动的叶块若都必须从外部进入，先取任何一处的入口割点都会断开其余部分，因此最多留下一处。其他叶块可从选中的点开始，按双连通图中从起点到入口的 st 编号依次推进，保留连接其余部分的入口到最后。向内逐块推进即可达到下界。

## Python 3 实现

```python
class Solution:
    def minimumCost(self, cost, roads):
        n = len(cost)
        if n == 1:
            return cost[0]
        graph = [[] for _ in cost]
        for x, y in roads:
            graph[x].append(y)
            graph[y].append(x)
        parent = [-1] * n
        seen = [-1] * n
        low = [0] * n
        seen[0] = 0
        timer = 0
        stack = [(0, iter(graph[0]))]
        pending = [0]
        blocks = []
        membership = [0] * n
        while stack:
            x, it = stack[-1]
            y = next(it, None)
            if y is not None:
                if seen[y] < 0:
                    timer += 1
                    parent[y] = x
                    low[y] = seen[y] = timer
                    pending.append(y)
                    stack.append((y, iter(graph[y])))
                elif y != parent[x] and seen[y] < low[x]:
                    low[x] = seen[y]
                continue
            stack.pop()
            p = parent[x]
            if p < 0:
                continue
            if low[x] < low[p]:
                low[p] = low[x]
            if low[x] >= seen[p]:
                block = [p]
                membership[p] += 1
                while True:
                    v = pending.pop()
                    block.append(v)
                    membership[v] += 1
                    if v == x:
                        break
                blocks.append(block)
        if len(blocks) == 1:
            return min(cost)
        prices = []
        for block in blocks:
            ordinary = [cost[v] for v in block if membership[v] == 1]
            if len(ordinary) == len(block) - 1:
                prices.append(min(ordinary))
        return sum(prices) - max(prices)
```

时间为 O(n+m)，辅助空间为 O(n+m)。

## 边界与验证

全图只有一个分量时支付最便宜的一个点即可。对于深链，显式栈能避免递归深度限制。

本地通过 2 组公开输入和 891 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

图 · 数组 · 双连通分量

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
