# 2402. 会议室 III

[力扣中国站原题](https://leetcode.cn/problems/meeting-rooms-iii/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2401-2500.md)

按原始开始时间安排会议，空闲时取最小编号会议室，没有空房就顺延并保持时长，求使用次数最多的会议室。

## 用空闲编号堆和占用结束时间堆安排会议

按会议开始时间排序，先释放所有已结束的房间。空闲堆只按编号排序，占用堆按结束时间和房间编号排序。无空房时弹出最早释放的房间并将新会议顺延。

## 为什么成立

更早开始的会议先占用未来空位，因而按原始开始时间依次处理即可兑现等待顺序。两个堆分别给出当前最小空闲编号和最早可用时刻的最小编号，恰好满足选房规则。

## Python 3 实现

```python
from heapq import heappush, heappop


class Solution:
    def mostBooked(self, n, meetings):
        available = list(range(n))
        occupied = []
        usage = [0] * n
        meetings.sort()
        for start, end in meetings:
            while occupied and occupied[0][0] <= start:
                heappush(available, heappop(occupied)[1])
            if available:
                room = heappop(available)
            else:
                ready, room = heappop(occupied)
                end += ready - start
            usage[room] += 1
            heappush(occupied, (end, room))
        return usage.index(max(usage))
```

时间为 O(n + m log m + m log(n+1))，辅助空间为 O(n + m)。

## 边界与验证

会议结束时刻可以立即接下一场，所以释放条件包含等号。使用次数相同时取最小编号。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 排序 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
