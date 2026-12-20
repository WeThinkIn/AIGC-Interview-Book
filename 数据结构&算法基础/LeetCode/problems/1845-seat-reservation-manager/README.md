# 1845. 座位预约管理系统

[力扣中国站原题](https://leetcode.cn/problems/seat-reservation-manager/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1801-1900.md)

管理连续编号的座位，每次预约返回当前最小的空闲编号，并支持退订。

## 按需分配新座位，用堆管理退订座位

用游标记录最小的从未分配编号，另用小根堆保留退回的编号。优先分配堆顶，堆空才启用新编号。

## 为什么成立

退回的座位都曾被分配过，因此编号一定小于游标。空闲集合由堆中编号和连续未用区间组成，从这两部分取最小值就满足规则。

## Python 3 实现

```python
from heapq import heappop, heappush


class SeatManager:
    def __init__(self, n):
        self.next_id = 1
        self.free = []

    def reserve(self):
        if self.free:
            return heappop(self.free)
        seat = self.next_id
        self.next_id += 1
        return seat

    def unreserve(self, seatNumber):
        heappush(self.free, seatNumber)
```

时间为 初始化 O(1)，每次操作至多 O(log n)，辅助空间为 O(n)。

## 边界与验证

题目保证预约时仍有空位，退订时对应座位已被占用。无需初始化全部座位。

本地通过 1 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

设计 · 堆（优先队列）

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
