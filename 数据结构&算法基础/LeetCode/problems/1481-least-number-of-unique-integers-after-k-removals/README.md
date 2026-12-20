# 1481. 不同整数的最少数目

[力扣中国站原题](https://leetcode.cn/problems/least-number-of-unique-integers-after-k-removals/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1401-1500.md)

恰好删除 k 个元素，使剩余不同整数种类尽量少。

## 按删除成本分桶消除低频值

彻底去掉某个值需要付出其出现次数。只给初始预算内的频次建桶，优先消除最低频的一批。

## 为什么成立

消除每种值的收益都为一，因此给定消除种数时选成本最低者最省。剩余预算无法完全消除下一种值时，任意部分删除都不会再改变种数。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def findLeastNumOfUniqueInts(self, arr, k):
        freq = Counter(arr)
        buckets = [0] * (k + 1)
        for count in freq.values():
            if count <= k:
                buckets[count] += 1
        remain = len(freq)
        for f in range(1, k + 1):
            if k < f:
                break
            remove = min(buckets[f], k // f)
            remain -= remove
            k -= remove * f
        return remain
```

时间为 O(n+k) 期望，辅助空间为 O(u+k)，u 为不同数值个数。

## 边界与验证

k 为零时无需建有效频次桶。能删掉所有元素时结果为零。

本地通过 2 组公开输入和 82 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 哈希表 · 计数

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
