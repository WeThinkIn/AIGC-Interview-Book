# 435. 无重叠区间

[力扣中国站原题](https://leetcode.cn/problems/non-overlapping-intervals/) · 中等 · [主实现](solution.py) · [对照实现](alternative.py) · [同组题目](../../catalog/0401-0500.md)

本次实测优先选用[对照实现](alternative.py)。时间击败百分比更高，这一版的内存击败百分比较低。[本题判题记录](https://leetcode.cn/problems/non-overlapping-intervals/submissions/764146869/)已核对 60/60 个用例。运行时间 72 ms，击败 **80.58%**，内存 48.3 MB，击败 25.44%。 [查看同语言对比](../../官方判题.md)

删除尽可能少的区间，使保留下来的区间互不重叠。

## 优先保留结束最早的区间

按右端点升序处理。只要当前区间的起点不早于上一个保留区间的终点就接纳，否则把它计为一次删除。

## 为什么成立

任一最优安排的首段都能换成结束最早的可选区间而不妨碍后续安排。反复使用该交换就能得到保留数量最大的集合。

## Python 3 实现

```python
class Solution:
    def eraseOverlapIntervals(self, intervals):
        intervals.sort(key=lambda p: p[1])
        last = float("-inf")
        removed = 0
        for l, r in intervals:
            if l < last:
                removed += 1
            else:
                last = r
        return removed
```

时间为 O(n log n)，辅助空间为 O(n)，用于排序。

## 对照实现 · 以右端点为排序键统计能保留的区间

按结束时间从早到晚排列，先选最早结束的区间，再从剩余区间中选择起点不早于上次结束时间的区间。

任意最优集合的第一个区间都可替换为最早结束者，其他区间仍能保留。对剩余可用区间递归应用这一结论，保留数最大。

时间为 O(n log n)，辅助空间为 O(n)，含排序临时空间。只在端点相接的两个区间可以同时保留。题目保证输入非空。

```python
from operator import itemgetter


class Solution:
    def eraseOverlapIntervals(self, intervals):
        intervals.sort(key=itemgetter(1))
        end = intervals[0][1]
        kept = 1
        for i in range(1, len(intervals)):
            a, b = intervals[i]
            if a >= end:
                kept += 1
                end = b
        return len(intervals) - kept
```

## 边界与验证

端点接触允许并存。排序会修改输入顺序。

本地通过 3 组公开输入和 65 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

贪心 · 数组 · 动态规划 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
