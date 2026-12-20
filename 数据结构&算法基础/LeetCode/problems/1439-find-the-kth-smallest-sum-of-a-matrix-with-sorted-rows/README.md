# 1439. 有序矩阵中的第 k 个最小数组和

[力扣中国站原题](https://leetcode.cn/problems/find-the-kth-smallest-sum-of-a-matrix-with-sorted-rows/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1401-1500.md)

每行选一个数相加，求所有选择对应的和中按非降序排第 k 的值。

## 逐行归并最小的 k 个部分和

对已有每个部分和，从新行第一列开始生成有序的加和序列。通过小根堆归并这些序列，只取最小的 k 项进入下一行。

## 为什么成立

对于被截掉的部分和，任取同一个后续组合，都有至少 k 个保留的部分和能产生不大于它的结果。因此截断不改变第 k 小值。

## Python 3 实现

```python
from heapq import heapify, heappop, heappush


class Solution:
    def kthSmallest(self, mat, k):
        sums = [0]
        for row in mat:
            heap = [(x + row[0], i, 0) for i, x in enumerate(sums)]
            heapify(heap)
            merged = []
            while heap and len(merged) < k:
                v, i, j = heappop(heap)
                merged.append(v)
                if j + 1 < len(row):
                    heappush(heap, (sums[i] + row[j + 1], i, j + 1))
            sums = merged
        return sums[-1]
```

时间为 O(mk log(k+1))，辅助空间为 O(k)。

## 边界与验证

相同数值的不同选法要分别计数。前几行不足 k 种时保留所有选择。

本地通过 3 组公开输入和 82 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 二分查找 · 矩阵 · 堆（优先队列）

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
