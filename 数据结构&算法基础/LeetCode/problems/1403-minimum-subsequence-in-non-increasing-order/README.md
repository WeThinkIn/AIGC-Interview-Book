# 1403. 非递增顺序的最小子序列

[力扣中国站原题](https://leetcode.cn/problems/minimum-subsequence-in-non-increasing-order/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1401-1500.md)

选出尽量少的元素使其和严格超过剩余之和，在同长度中优先和更大者，降序返回。

## 从最大值向下按频次取数

统计有限值域中的频次，把所需最小和定为总和的一半向下取整再加一。按值递减依次取足需要的副本。

## 为什么成立

任何给定长度的选择都不会比相同长度的最大若干项之和更大。第一次超过阈值的长度最短，且同时保证该长度的和最大。

## Python 3 实现

```python
class Solution:
    def minSubsequence(self, nums):
        freq = [0] * 101
        for x in nums:
            freq[x] += 1
        need = sum(nums) // 2 + 1
        result = []
        for x in range(100, 0, -1):
            if freq[x]:
                take = min(freq[x], (need + x - 1) // x)
                result.extend([x] * take)
                need -= take * x
                if need <= 0:
                    break
        return result
```

时间为 O(n+U)，U=100，辅助空间为 O(U+n)，含批量追加片段。

## 边界与验证

恰好等于另一部分的和不够。最后一个值可能只需取部分副本。

本地通过 2 组公开输入和 82 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
