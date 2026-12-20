# LCR 060. 前 K 个高频元素

[力扣中国站原题](https://leetcode.cn/problems/g5c51o/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

找出数组中出现次数最多的 k 个不同值，返回顺序不限。

## 按出现次数分桶后从高到低取值

先用 Counter 统计每个值的出现次数。以频次为下标建立桶，仅对实际出现的频次创建列表。倒序扫描频次，积累至少 k 个值时停止。

## 为什么成立

频次上限是数组长度，且每个不同值只进入一个桶。遍历时已经收集的元素出现次数都不低于未遍历部分，取满 k 项后不会被后面的元素替代。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def topKFrequent(self, nums, k):
        freq = Counter(nums)
        buckets = [None] * (max(freq.values()) + 1)
        for x, count in freq.items():
            if buckets[count] is None:
                buckets[count] = []
            buckets[count].append(x)
        result = []
        for group in reversed(buckets):
            if group:
                result.extend(group)
                if len(result) >= k:
                    return result[:k]
```

时间为 期望 O(n)，辅助空间为 O(n)。

## 边界与验证

同一频次可能有多个值，不能让一个值覆盖另一个。测试应检查返回项互异及其频次排序，避免依赖某个固定顺序。

本地通过 2 组公开输入和 45 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 分治 · 桶排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
