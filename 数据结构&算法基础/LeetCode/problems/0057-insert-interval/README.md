# 57. 插入区间

[力扣中国站原题](https://leetcode.cn/problems/insert-interval/) · 中等 · [主实现](solution.py) · [对照实现](alternative.py) · [同组题目](../../catalog/0001-0100.md)

本次实测优先选用[对照实现](alternative.py)。时间击败百分比更高，这一版的内存击败百分比较低。[本题判题记录](https://leetcode.cn/problems/insert-interval/submissions/764041173/)已核对 158/158 个用例。运行时间 0 ms，击败 **100.00%**，内存 21.2 MB，击败 23.61%。 [查看同语言对比](../../官方判题.md)

在按起点排序且互不重叠的闭区间中插入新区间，并合并相交部分。

## 先保留左侧，再合并重叠段

先输出所有完全在新区间左侧的区间。接着只要下一段的起点没有越过当前右端，就扩展合并区间。最后输出剩余右侧区间。

## 为什么成立

原区间已经有序且互斥，能被新区间连接的区间只能形成连续的一段。遇到第一个起点大于当前右端的区间后，更后面的区间也都不相交。

## Python 3 实现

```python
class Solution:
    def insert(
        self, intervals: list[list[int]], newInterval: list[int]
    ) -> list[list[int]]:
        lo, hi = newInterval
        result = []
        i, n = 0, len(intervals)
        while i < n and intervals[i][1] < lo:
            result.append(intervals[i])
            i += 1
        while i < n and intervals[i][0] <= hi:
            a, b = intervals[i]
            lo, hi = min(a, lo), max(b, hi)
            i += 1
        result.append([lo, hi])
        result.extend(intervals[j] for j in range(i, n))
        return result
```

时间为 O(n)，辅助空间为 O(1)，不含输出。

## 对照实现 · 二分定位重叠区间

对右端点找第一个不小于新区间左界的位置，对左端点找第一个大于新区间右界的位置。只需合并这两个位置之间的部分。

原区间互斥且有序，两种端点都递增。两次二分之外的元素必然在新区间一侧，中间的每一项都相交，因此合并端点只需检查首尾。

时间为 O(log n + k)，k 是输出区间数，辅助空间为 O(k)，含切片。相接的闭区间需要合并。两次二分落到同一处时只插入，后缀切片会临时占用空间。

```python
from bisect import bisect_left, bisect_right
from operator import itemgetter


class Solution:
    def insert(self, intervals, newInterval):
        a, b = newInterval
        i = bisect_left(intervals, a, key=itemgetter(1))
        j = bisect_right(intervals, b, lo=i, key=itemgetter(0))
        if i < j:
            a = min(a, intervals[i][0])
            b = max(b, intervals[j - 1][1])
        out = intervals[:i]
        out.append([a, b])
        out.extend(intervals[j:])
        return out
```

## 边界与验证

闭区间共用端点时也要合并。空输入应返回只含新区间的列表。

本地通过 2 组公开输入和 100 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
