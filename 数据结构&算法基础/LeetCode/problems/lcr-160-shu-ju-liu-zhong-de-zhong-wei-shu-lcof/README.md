# LCR 160. 数据流中的中位数

[力扣中国站原题](https://leetcode.cn/problems/shu-ju-liu-zhong-de-zhong-wei-shu-lcof/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

数据流不断加入整数，随时返回当前中位数。

## 用两个堆维护有序分割

用负数最小堆表示较小一半的最大堆，用正常最小堆表示较大一半。两侧等长时将大堆与新数中的最小值转入小半边，反之将小半边与新数中的最大值转入大半边。

## 为什么成立

每步后较小一半的最大值不超过较大一半的最小值，两堆大小相等或较小一半多一项。奇数个元素时取前者堆顶，偶数时取两边堆顶平均值。

## Python 3 实现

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

本地通过 2 组公开输入和 70 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

设计 · 双指针 · 数据流 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
