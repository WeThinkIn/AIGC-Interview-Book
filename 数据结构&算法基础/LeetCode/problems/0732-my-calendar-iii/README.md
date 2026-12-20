# 732. 我的日程安排表 III

[力扣中国站原题](https://leetcode.cn/problems/my-calendar-iii/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0701-0800.md)

[本题判题记录](https://leetcode.cn/problems/my-calendar-iii/submissions/764155702/)已核对 98/98 个用例。运行时间 392 ms，击败 **89.23%**，内存 22.1 MB，击败 24.61%。 [查看同语言对比](../../官方判题.md)

每次加入一个日程区间，返回任一时刻同时进行的最大日程数。

## 用动态线段树维护重叠峰值

把坐标范围递归二分，日程完全覆盖某段时只记录整段增量，部分覆盖时递归更新相交的子段，最后读根节点的最大值。

## 为什么成立

根到某个时刻的路径上所有整段增量之和就是该时刻的覆盖次数。一个节点的最大路径和等于自身增量加两棵子树中的较大最大路径和，因此更新时无需逐点扫描。

## Python 3 实现

```python
class MyCalendarThree:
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
        return self.peak[1]
```

时间为 单次 O(log U)，U 为坐标上界，辅助空间为 Q 次预订后 O(Q log U)。

## 边界与验证

未建立的子段按额外覆盖零次计算。左闭右开的分段不会把相邻预订误判成重合。

本地通过 1 组公开输入和 45 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

设计 · 线段树 · 二分查找 · 有序集合

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
