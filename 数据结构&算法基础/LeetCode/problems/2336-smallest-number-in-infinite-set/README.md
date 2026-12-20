# 2336. 无限集中的最小数字

[力扣中国站原题](https://leetcode.cn/problems/smallest-number-in-infinite-set/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2301-2400.md)

维护初始包含所有正整数的集合，支持取走最小值和把已取走的整数放回。

## 用递增边界代表无限后缀，小根堆管理放回的数

用一个整数表示首次尚未被取走的正数。比它小且被放回的值存进小根堆，同时用集合去重。取数优先取堆顶，堆空才推进边界。

## 为什么成立

当前集合始终分成连续的无限后缀和边界以下有限个放回值。后者中的每个数都小于后缀首项，故两种情况下的最小值都能直接得到。

## Python 3 实现

```python
from heapq import heappush, heappop


class SmallestInfiniteSet:
    def __init__(self):
        self.bound = 1
        self.heap = []
        self.added = set()

    def popSmallest(self):
        if self.heap:
            x = heappop(self.heap)
            self.added.remove(x)
            return x
        x = self.bound
        self.bound += 1
        return x

    def addBack(self, num):
        if num < self.bound and num not in self.added:
            self.added.add(num)
            heappush(self.heap, num)
```

时间为 单次 O(log(q+1))，辅助空间为 O(q)，q 为操作次数。

## 边界与验证

大于等于边界的数本就在集合中，同一个较小的数也不能重复放回。

本地通过 1 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

设计 · 哈希表 · 有序集合 · 堆（优先队列）

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
