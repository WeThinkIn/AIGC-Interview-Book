# LCR 061. 查找和最小的 K 对数字

[力扣中国站原题](https://leetcode.cn/problems/qn8gGX/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

给出两个升序数组，找出元素和最小的 k 个跨数组数对。

## 把有序数对矩阵按行多路归并

选择较短数组作为行。每行固定一个值，与另一数组从头向后依次配对。小根堆保存每行尚未输出的最小和，每次弹出后只补入同一行的下一列。

## 为什么成立

每行的和不降，所有未输出数对的最小者必在各行当前候选中。若行数大于 k，后续各行的首项也不小于前 k 行首项，只保留前 k 行即可。r 为 k 和两数组长度的最小值。

## Python 3 实现

```python
from heapq import heapify, heappop, heappush


class Solution:
    def kSmallestPairs(self, nums1, nums2, k):
        if not nums1 or not nums2:
            return []
        swap = len(nums1) > len(nums2)
        a, b = (nums2, nums1) if swap else (nums1, nums2)
        heap = [(a[i] + b[0], i, 0) for i in range(min(k, len(a)))]
        heapify(heap)
        result = []
        while heap and len(result) < k:
            _, i, j = heappop(heap)
            result.append([b[j], a[i]] if swap else [a[i], b[j]])
            if j + 1 < len(b):
                heappush(heap, (a[i] + b[j + 1], i, j + 1))
        return result
```

时间为 O(r+k log(r+1))，辅助空间为 O(r)。

## 边界与验证

按下标区分相同数字产生的数对，不能先去重。交换长短数组后要还原原有的输出次序。

本地通过 3 组公开输入和 90 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 堆（优先队列）

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
