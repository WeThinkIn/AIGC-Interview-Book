# 295. 数据流的中位数

[中国站原题](https://leetcode.cn/problems/find-median-from-data-stream/) · 堆 · 困难 · [Python 3 源码](solution.py) · [题单](../../README.md)

[本题判题记录](https://leetcode.cn/problems/find-median-from-data-stream/submissions/764030133/)已核对 22/22 个用例。运行时间 128 ms，击败 **93.43%**，内存 42.2 MB，击败 15.96%。 [查看同语言对比](../../官方判题.md)

数据流不断加入整数，随时返回当前中位数。

## 用两个堆维护有序分割

用负数最小堆表示较小一半的最大堆，用正常最小堆表示较大一半。两侧等长时将大堆与新数中的最小值转入小半边，反之将小半边与新数中的最大值转入大半边。

## 为什么成立

每步后较小一半的最大值不超过较大一半的最小值，两堆大小相等或较小一半多一项。奇数个元素时取前者堆顶，偶数时取两边堆顶平均值。

## Python 3

```python
from heapq import heappush, heappushpop


class MedianFinder:
    def __init__(self):
        self.small = []
        self.large = []

    def addNum(self, num: int) -> None:
        if len(self.small) == len(self.large):
            heappush(self.small, -heappushpop(self.large, num))
        else:
            heappush(self.large, -heappushpop(self.small, -num))

    def findMedian(self) -> float:
        if len(self.small) > len(self.large):
            return float(-self.small[0])
        return (self.large[0] - self.small[0]) / 2
```

时间为 插入 O(log n)，查询 O(1)，辅助空间为 O(n)。

## 边界与验证

小半边保存的是相反数，读取堆顶时要还原符号。先插入再弹出与直接替换堆顶的语义不同，空堆时尤其明显。

本地已核对 1 组公开输入和 45 组补充用例。已核对力扣中国站的判题结果。 [核对记录](verification.json)

[上一题 · 前 K 个高频元素](../0347-top-k-frequent-elements/README.md) · [下一题 · 买卖股票的最佳时机](../0121-best-time-to-buy-and-sell-stock/README.md)
