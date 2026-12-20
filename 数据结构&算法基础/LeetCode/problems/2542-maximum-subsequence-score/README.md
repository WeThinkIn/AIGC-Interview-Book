# 2542. 最大子序列的分数

[力扣中国站原题](https://leetcode.cn/problems/maximum-subsequence-score/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2501-2600.md)

选 k 个下标，最大化第一数组的选中元素和与第二数组选中最小值的乘积。

## 按最小值降序扫描并保留前 k 大的和

按第二数组从大到小处理下标。用小根堆保存当前第一数组中的 k 个最大值及其和，乘以当前阈值。

## 为什么成立

当前选出的元素在第二数组中都至少达到阈值，乘积估计不会超过其真实得分。当遍历完最优方案的最小值这一组时，堆中总和至少和最优方案一样大。

## Python 3 实现

```python
from heapq import heappush, heapreplace


class Solution:
    def maxScore(self, nums1, nums2, k):
        heap = []
        total = ans = 0
        for b, a in sorted(zip(nums2, nums1), reverse=True):
            if len(heap) < k:
                heappush(heap, a)
                total += a
            elif a > heap[0]:
                total += a - heapreplace(heap, a)
            if len(heap) == k:
                ans = max(ans, b * total)
        return ans
```

时间为 O(n log n)，辅助空间为 O(n)。

## 边界与验证

同一阈值的元素逐一进入，组末就能比较完整候选。题中数值非负保证乘法保序。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 排序 · 堆（优先队列）

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
