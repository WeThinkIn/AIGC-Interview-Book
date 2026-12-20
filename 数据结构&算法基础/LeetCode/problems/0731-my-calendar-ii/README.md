# 731. 我的日程安排表 II

[力扣中国站原题](https://leetcode.cn/problems/my-calendar-ii/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0701-0800.md)

[本题判题记录](https://leetcode.cn/problems/my-calendar-ii/submissions/764155626/)已核对 97/97 个用例。运行时间 1118 ms，击败 **29.85%**，内存 26.1 MB，击败 10.45%。 [查看同语言对比](../../官方判题.md)

维护半开日程区间，拒绝会造成三重重叠的新预订。

## 动态线段树试加并撤销冲突

把预订区间的覆盖次数临时加一。树根记录全局最大重叠数，只要超过二，就沿原来的区间再减一并拒绝。

## 为什么成立

每个节点维护本段统一增加量，以及它和两个子段最大额外覆盖量之和。局部更新只需沿路径重算，根值始终对应实际最大次数。反向更新覆盖相同分段，能完全还原。

## Python 3 实现

```python
class MyCalendarTwo:
    def __init__(self):
        self.offset = {}
        self.peak = {}

    def _update(self, left, right, change, node=1, lo=0, hi=10**9):
        if left <= lo and hi <= right:
            self.offset[node] = self.offset.get(node, 0) + change
            self.peak[node] = self.peak.get(node, 0) + change
            return
        mid = (lo + hi) // 2
        if left < mid:
            self._update(left, right, change, 2 * node, lo, mid)
        if mid < right:
            self._update(left, right, change, 2 * node + 1, mid, hi)
        self.peak[node] = self.offset.get(node, 0) + max(
            self.peak.get(2 * node, 0), self.peak.get(2 * node + 1, 0)
        )

    def book(self, startTime, endTime):
        self._update(startTime, endTime, 1)
        if self.peak[1] > 2:
            self._update(startTime, endTime, -1)
            return False
        return True
```

时间为 单次 O(log U)，U 为坐标上界，辅助空间为 Q 次预订后 O(Q log U)。

## 边界与验证

端点相接的日程可以共存。坐标范围很大，只对访问到的树节点分配空间。

本地通过 1 组公开输入和 45 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

设计 · 线段树 · 数组 · 二分查找

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
