# 373. 查找和最小的 K 对数字

[力扣中国站原题](https://leetcode.cn/problems/find-k-pairs-with-smallest-sums/) · 中等 · [主实现](solution.py) · [对照实现](alternative.py) · [同组题目](../../catalog/0301-0400.md)

本次实测优先选用[对照实现](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。[本题判题记录](https://leetcode.cn/problems/find-k-pairs-with-smallest-sums/submissions/764159356/)已核对 32/32 个用例。运行时间 54 ms，击败 **94.82%**，内存 37.6 MB，击败 96.15%。 [查看同语言对比](../../官方判题.md)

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

## 对照实现 · 弹出一行首项时才启用下一行

把固定第一个下标的数对看作一行。初始只加入第一行的首项，弹出某行首项后才把下一行首项放入堆，每行内部照常向右推进。

行首的和随行号非递减。尚未启用的行不可能比当前最后一个已启用且未弹出的行首更小，因此延迟放入不会漏掉更优数对。

时间为 O(k log(min(n,k)+1))，n 为第一个数组长度，辅助空间为 O(min(n,k))，不计输出。只在第一列展开下一行，每个下标组合恰好入堆一次。相同值的不同下标仍可产生相同的输出对。

```python
from heapq import heappop, heappush


class Solution:
    def kSmallestPairs(self, nums1, nums2, k):
        if not nums1 or not nums2:
            return []
        heap = [(nums1[0] + nums2[0], 0, 0)]
        ans = []
        while heap and len(ans) < k:
            _, i, j = heappop(heap)
            ans.append([nums1[i], nums2[j]])
            if j + 1 < len(nums2):
                heappush(heap, (nums1[i] + nums2[j + 1], i, j + 1))
            if not j and i + 1 < len(nums1):
                heappush(heap, (nums1[i + 1] + nums2[0], i + 1, 0))
        return ans
```

## 边界与验证

按下标区分相同数字产生的数对，不能先去重。交换长短数组后要还原原有的输出次序。

本地通过 2 组公开输入和 90 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组 · 堆（优先队列）

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
