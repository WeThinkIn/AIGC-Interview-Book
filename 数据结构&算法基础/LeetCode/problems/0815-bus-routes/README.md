# 815. 公交路线

[力扣中国站原题](https://leetcode.cn/problems/bus-routes/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0801-0900.md)

已知循环运行的公交线路，求从起点到终点最少需要乘坐多少辆公交车。

## 按换乘次数扩展公交线路

先建站点到线路的反向表，从起点开始广搜。每次第一次乘上一条线路，就把沿线全部站点记为多乘一辆车可达，并将此线路标为已用。

## 为什么成立

循环线路允许一次乘车到达线上的任意站。广搜按乘车次数递增，第一次展开线路时就提供了经过这条线路的最优到达次数，再展开没有收益。

## Python 3 实现

```python
from collections import defaultdict, deque


class Solution:
    def numBusesToDestination(self, routes, source, target):
        if source == target:
            return 0
        routes_by_stop = defaultdict(list)
        for i, line in enumerate(routes):
            for stop in line:
                routes_by_stop[stop].append(i)
        used = set()
        q = deque([(source, 0)])
        while q:
            stop, d = q.popleft()
            for i in routes_by_stop.pop(stop, ()):
                if i in used:
                    continue
                used.add(i)
                for x in routes[i]:
                    if x == target:
                        return d + 1
                    if x in routes_by_stop:
                        q.append((x, d + 1))
        return -1
```

时间为 O(L) 期望，L 为线路站点总数，辅助空间为 O(L)。

## 边界与验证

同站出发与到达时答案为零。弹出站点后移除其线路表，防止重复处理大量共用站。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

广度优先搜索 · 数组 · 哈希表

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
