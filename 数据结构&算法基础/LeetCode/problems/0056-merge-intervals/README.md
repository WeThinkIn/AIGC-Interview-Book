# 56. 合并区间

[中国站原题](https://leetcode.cn/problems/merge-intervals/) · 普通数组 · 中等 · [主实现](solution.py) · [对照实现](alternative.py) · [题单](../../README.md)

本次实测优先选用[对照实现](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。[本题判题记录](https://leetcode.cn/problems/merge-intervals/submissions/764032068/)已核对 172/172 个用例。运行时间 3 ms，击败 **90.40%**，内存 22.1 MB，击败 76.34%。 [查看同语言对比](../../官方判题.md)

将所有重叠的闭区间合并，使结果区间互不重叠且覆盖范围保持不变。

## 按左端排序后只与最后一段比较

先按起点排序。下一段起点大于最后一段终点时新开一段，否则将终点更新为两者较大者。

## 为什么成立

后续起点单调不减。某个区间一旦与当前段分离，它之前的所有已完成区间都不可能再与新输入相交，因此只需检查最后一段。

## Python 3

```python
class Solution:
    def merge(self, intervals: list[list[int]]) -> list[list[int]]:
        intervals.sort()
        result = []
        for start, end in intervals:
            if not result or start > result[-1][1]:
                result.append([start, end])
            elif end > result[-1][1]:
                result[-1][1] = end
        return result
```

时间为 O(n log n)，辅助空间为 O(n)。

## 对照实现 · 只按起点排序并复用区间

按起点排序后，让变量 last 指向当前合并区间，直接更新它的右端点。另一个区间出现时才追加新对象的引用。

起点递增意味着未来区间无法跨过一个已经断开的空隙。只需要与最后一个区间比较。

时间为 O(n log n)，辅助空间为 O(n) 排序缓冲。直接复用输入中的子列表，原数据会改变。若调用方需要保留原始区间，应在调用前复制。

```python
from operator import itemgetter


class Solution:
    def merge(self, intervals):
        intervals.sort(key=itemgetter(0))
        last = intervals[0]
        result = [last]
        for seg in intervals:
            if seg[0] > last[1]:
                last = seg
                result.append(last)
            elif seg[1] > last[1]:
                last[1] = seg[1]
        return result
```

## 边界与验证

闭区间 [1,4] 和 [4,7] 共享端点，应合为一段。排序会改变输入次序，Python 排序还会使用临时空间。

本地已核对 3 组公开输入和 45 组补充用例。已核对力扣中国站的判题结果。 [核对记录](verification.json)

[上一题 · 最大子数组和](../0053-maximum-subarray/README.md) · [下一题 · 轮转数组](../0189-rotate-array/README.md)
