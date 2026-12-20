# 2532. 过桥的时间

[力扣中国站原题](https://leetcode.cn/problems/time-to-cross-a-bridge/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2501-2600.md)

有 k 名工人共用一座桥搬运 n 个箱子，按岸边优先级和工人效率规则，求最后一个箱子到达左岸的时刻。

## 用四个优先队列推进过桥和装卸事件

两岸各有等待过桥的优先队列，另建两个按完成时刻排序的装卸队列。桥空闲时先释放已完成工作的人，再优先安排右岸人员。两岸都无法过桥时直接跳到最近的有效完成时刻。

## 为什么成立

桥被占用期间无法再做过桥决策，所以只需在桥空闲的时刻处理已经发生的装卸事件。每个箱子恰好对应一次去程和一次返程，堆顶决定下一次事件。

## Python 3 实现

```python
from heapq import heapify, heappush, heappop


class Solution:
    def findCrossingTime(self, n, k, time):
        rank = [(-x - z, -i) for i, (x, _, z, _) in enumerate(time)]
        left = rank[:]
        heapify(left)
        right = []
        picking = []
        putting = []
        now = 0
        while n or right or picking:
            while picking and picking[0][0] <= now:
                _, i = heappop(picking)
                heappush(right, rank[i])
            while putting and putting[0][0] <= now:
                _, i = heappop(putting)
                heappush(left, rank[i])
            if right:
                i = -heappop(right)[1]
                now += time[i][2]
                heappush(putting, (now + time[i][3], i))
            elif n and left:
                i = -heappop(left)[1]
                now += time[i][0]
                n -= 1
                heappush(picking, (now + time[i][1], i))
            else:
                now = min(
                    picking[0][0] if picking else float("inf"),
                    putting[0][0] if n and putting else float("inf"),
                )
        return now
```

时间为 O(k+n log(k+1))，辅助空间为 O(k)。

## 边界与验证

出发去右岸就预留一个箱子，以免派出多余工人。最后一次返回左岸即结束，不再加上卸货时间。

本地通过 2 组公开输入和 85 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 模拟 · 堆（优先队列）

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
