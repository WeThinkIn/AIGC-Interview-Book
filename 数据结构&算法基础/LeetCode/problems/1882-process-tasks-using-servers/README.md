# 1882. 使用服务器处理任务

[力扣中国站原题](https://leetcode.cn/problems/process-tasks-using-servers/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1801-1900.md)

按到达次序分配任务，优先使用空闲服务器中权重最小、编号最小的服务器。

## 分别维护空闲服务器与任务结束时刻

空闲堆按权重和编号排序，忙碌堆按完成时间排序。轮到每个任务时，若没有空闲服务器就推进到最早完成时刻，再释放当前所有已结束任务的服务器。

## 为什么成立

各任务必须按到达顺序开始，当前任务最早只能在到达且前序任务已分配后执行。此时若服务器全忙，首个结束时刻就是下一个决策点，批量释放后堆顶满足所有优先条件。

## Python 3 实现

```python
from heapq import heapify, heappush, heappop


class Solution:
    def assignTasks(self, servers, tasks):
        free = [(w, i) for i, w in enumerate(servers)]
        heapify(free)
        busy = []
        now = 0
        out = []
        for t, d in enumerate(tasks):
            now = max(t, now)
            if not free:
                now = max(now, busy[0][0])
            while busy and busy[0][0] <= now:
                _, w, i = heappop(busy)
                heappush(free, (w, i))
            w, i = heappop(free)
            out.append(i)
            heappush(busy, (now + d, w, i))
        return out
```

时间为 O(n+m log(n+1))，n 为服务器数，m 为任务数，辅助空间为 O(n)，不计输出。

## 边界与验证

同时完成的服务器必须全部释放后再选择。积压任务可在同一时刻分配给不同服务器。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 堆（优先队列）

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
