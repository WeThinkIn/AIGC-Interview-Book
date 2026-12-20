# 703. 数据流中的第 K 大元素

[力扣中国站原题](https://leetcode.cn/problems/kth-largest-element-in-a-stream/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0701-0800.md)

[本题判题记录](https://leetcode.cn/problems/kth-largest-element-in-a-stream/submissions/764154161/)已核对 12/12 个用例。运行时间 14 ms，击败 **77.63%**，内存 25.2 MB，击败 44.90%。 [查看同语言对比](../../官方判题.md)

依次加入数据流中的新数，每次返回当前第 k 大的元素。

## 用容量为 k 的小根堆保存前 k 大值

堆中不足 k 项时直接加入，已有 k 项时仅在新值更大时替换堆顶，堆顶始终是当前保留集合中的最小值。

## 为什么成立

超过 k 个值后，任何不大于堆顶的新值都不会改变第 k 大值。较大值则必淘汰此前保留的最小项。

## Python 3 实现

```python
from heapq import heapify, heappush, heapreplace


class KthLargest:
    def __init__(self, k, nums):
        self.k = k
        self.top = nums[:k]
        heapify(self.top)
        for i in range(k, len(nums)):
            if nums[i] > self.top[0]:
                heapreplace(self.top, nums[i])

    def add(self, val):
        heap = self.top
        if len(heap) < self.k:
            heappush(heap, val)
        elif val > heap[0]:
            heapreplace(heap, val)
        return heap[0]
```

时间为 初始化 O(n log(k+1))，添加 O(log(k+1))，辅助空间为 O(k)。

## 边界与验证

按出现次数参与排名，不能用集合去重。第一次数值加入后，题目保证已有至少 k 个值。

本地通过 2 组公开输入和 90 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

树 · 设计 · 二叉搜索树 · 二叉树

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
