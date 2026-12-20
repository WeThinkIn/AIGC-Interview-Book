# 2389. 和有限的最长子序列

[力扣中国站原题](https://leetcode.cn/problems/longest-subsequence-with-limited-sum/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2301-2400.md)

对每个给定上限，找出元素和不超过上限的最长子序列长度。

## 排序前缀和给出每种长度的最小代价

把数组升序排列并记录前缀和，每个查询在前缀和中二分寻找最后一个不超过限制的位置。

## 为什么成立

任取 t 个元素都不可能比最小的 t 个元素之和更低，而这些元素总能按原下标组成子序列。由于各项为正，前缀和递增，右二分的位置就是最大可行长度。

## Python 3 实现

```python
from bisect import bisect_right
from itertools import accumulate


class Solution:
    def answerQueries(self, nums, queries):
        prefix = list(accumulate(sorted(nums)))
        return [bisect_right(prefix, x) for x in queries]
```

时间为 O((n+q) log(n+1))，辅助空间为 O(n)，不计结果数组。

## 边界与验证

查询小于最小单项时返回零。前缀和刚好等于上限也可以选择。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 二分查找 · 前缀和

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
