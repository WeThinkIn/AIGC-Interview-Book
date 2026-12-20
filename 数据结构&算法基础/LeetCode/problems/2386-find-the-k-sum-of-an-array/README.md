# 2386. 找出数组的第 K 大和

[力扣中国站原题](https://leetcode.cn/problems/find-the-k-sum-of-an-array/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2301-2400.md)

所有下标子集的和按从大到小排列，相同数值的不同子集分别计数，求第 k 项。

## 从最大和出发按代价递增枚举子集

先选全部正数得到最大和，翻转任意下标的选择状态都会损失其绝对值。取最小的 k−1 个绝对值，用小根堆从最小单项开始，按追加下一项或将末项换成下一项扩展。

## 为什么成立

非空子集按最大下标分类，若包含前一项则由追加得到，否则由替换末项得到，故每个下标子集有唯一来源。两个扩展都不减小损失，堆按序给出最小损失。更大的单项之前已有空集和 k−1 个不更贵的单项，足以确定第 k 个值。

## Python 3 实现

```python
from heapq import nsmallest, heappop, heappush


class Solution:
    def kSum(self, nums, k):
        best = sum(x for x in nums if x > 0)
        if k == 1:
            return best
        a = nsmallest(k - 1, map(abs, nums))
        heap = [(a[0], 0)]
        for _ in range(k - 1):
            loss, i = heappop(heap)
            if i + 1 < len(a):
                nxt = a[i + 1]
                heappush(heap, (loss + nxt, i + 1))
                heappush(heap, (loss - a[i] + nxt, i + 1))
        return best - loss
```

时间为 O(n log(k+1) + k log(k+1))，辅助空间为 O(k)。

## 边界与验证

零和相同数字会产生重复的和，不能去重。第一名是零损失的选择，k 为一时直接返回。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 排序 · 堆（优先队列）

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
