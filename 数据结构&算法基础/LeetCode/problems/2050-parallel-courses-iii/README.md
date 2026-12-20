# 2050. 并行课程 III

[力扣中国站原题](https://leetcode.cn/problems/parallel-courses-iii/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2001-2100.md)

课程可并行修读但须满足先修条件，求完成全部课程的最少月份。

## 沿先修关系传播最早完课时间

按拓扑序安排课程。每门课的最早结束时间是自身学时加上所有前置课程中最晚的结束时间，逐条边传播较大值。

## 为什么成立

所有前提都完成才能开始当前课程，故最晚前驱给出开始时间下界。没有并行数量上限，一旦满足前提就立刻开课，能同时实现所有这些下界。

## Python 3 实现

```python
from collections import deque


class Solution:
    def minimumTime(self, n, relations, time):
        adj = [[] for _ in time]
        ind = [0] * n
        for a, b in relations:
            adj[a - 1].append(b - 1)
            ind[b - 1] += 1
        q = deque(i for i, d in enumerate(ind) if d == 0)
        finish = time.copy()
        while q:
            i = q.popleft()
            for j in adj[i]:
                finish[j] = max(finish[j], finish[i] + time[j])
                ind[j] -= 1
                if not ind[j]:
                    q.append(j)
        return max(finish)
```

时间为 O(n+m)，辅助空间为 O(n+m)。

## 边界与验证

没有前置课程的课可在起始时刻开始。独立的多条课程链只取最晚结束时间。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

图 · 拓扑排序 · 数组 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
