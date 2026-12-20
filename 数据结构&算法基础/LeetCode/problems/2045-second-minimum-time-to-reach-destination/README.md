# 2045. 到达目的地的第二短时间

[力扣中国站原题](https://leetcode.cn/problems/second-minimum-time-to-reach-destination/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2001-2100.md)

所有边耗时相同且信号灯同步，绿灯必须立即出发，求从一号点到终点的第二小不同用时。

## 先求次短边数，再按统一信号灯模拟时间

广度优先搜索按步数扩展，每个点只记录最先出现的两个不同步数。找到终点的第二种长度后，逐步计算每条边前的红灯等待与行驶时间。

## 为什么成立

从同一时刻出发，相同步数必然有相同总耗时，多走一步耗时严格增加。到某点的第三种长度若能接到终点，两种更短前缀也能接同样的后缀，因此不可能贡献次短答案。

## Python 3 实现

```python
from collections import deque


class Solution:
    def secondMinimum(self, n, edges, time, change):
        adj = [[] for _ in range(n + 1)]
        for x, y in edges:
            adj[x].append(y)
            adj[y].append(x)
        first = [-1] * (n + 1)
        second = [-1] * (n + 1)
        first[1] = 0
        q = deque([(1, 0)])
        while q:
            x, d = q.popleft()
            if x == n and d == second[n]:
                break
            for y in adj[x]:
                if first[y] < 0:
                    first[y] = d + 1
                elif first[y] != d + 1 and second[y] < 0:
                    second[y] = d + 1
                else:
                    continue
                q.append((y, d + 1))
        now = 0
        for _ in range(second[n]):
            if (now // change) & 1:
                now += change - now % change
            now += time
        return now
```

时间为 O(n+m)，辅助空间为 O(n+m)。

## 边界与验证

允许重复经过节点和边，也可先到终点再绕回。多条同长度最短路线只算一个时间。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

广度优先搜索 · 图 · k 短路 · 最短路

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
