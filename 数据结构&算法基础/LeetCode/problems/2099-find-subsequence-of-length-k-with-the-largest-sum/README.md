# 2099. 找到和最大的长度为 K 的子序列

[力扣中国站原题](https://leetcode.cn/problems/find-subsequence-of-length-k-with-the-largest-sum/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2001-2100.md)

选一个长度为 k 的子序列，使元素之和最大，允许多个正确答案。

## 按前 k 大元素的频次保留原有次序

找出最大的 k 个数并统计所需副本数。再按原顺序逐个选择仍有配额的数，直到凑足 k 项。

## 为什么成立

如果选中值小于某个未选值，交换并按下标重排就能增加总和，所以选择最大的 k 个数达到上界。按原数组次序收集这些值就能同时满足子序列要求。

## Python 3 实现

```python
from heapq import nlargest
from collections import Counter


class Solution:
    def maxSubsequence(self, nums, k):
        need = Counter(nlargest(k, nums))
        ans = []
        for v in nums:
            if need[v]:
                ans.append(v)
                need[v] -= 1
                if len(ans) == k:
                    break
        return ans
```

时间为 O(n log(k+1))，辅助空间为 O(k)。

## 边界与验证

第 k 大值可以重复，只取需要的次数。即使全部为负也必须选足 k 项。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 排序 · 堆（优先队列）

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
