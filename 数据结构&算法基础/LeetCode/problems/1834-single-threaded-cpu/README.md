# 1834. 单线程 CPU

[力扣中国站原题](https://leetcode.cn/problems/single-threaded-cpu/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1801-1900.md)

模拟单线程处理器，空闲时选择已到达且用时最短的任务，平局选下标最小者。

## 按到达时间加入任务并按工时取堆顶

先排序到达时间。每个决策时刻，把当前已到达的任务压入按工时、下标排序的小根堆。没有等待任务时直接跳到下一次到达。

## 为什么成立

每次取出任务前，堆内恰好是已到达且未执行的所有任务，堆顶满足题目两重优先级。任务不会被中断，时钟可以直接推进到完成时刻。

## Python 3 实现

```python
from heapq import heappush, heappop


class Solution:
    def getOrder(self, tasks):
        order = sorted((t, d, i) for i, (t, d) in enumerate(tasks))
        i = clock = 0
        ready = []
        ans = []
        while i < len(tasks) or ready:
            if not ready:
                clock = max(clock, order[i][0])
            while i < len(tasks) and order[i][0] <= clock:
                _, d, j = order[i]
                heappush(ready, (d, j))
                i += 1
            d, j = heappop(ready)
            ans.append(j)
            clock += d
        return ans
```

时间为 O(n log n)，辅助空间为 O(n)。

## 边界与验证

与上一任务完成同时到达的任务也要在选择前入堆。空闲跳转不能使时间倒退。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 排序 · 堆（优先队列）

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
