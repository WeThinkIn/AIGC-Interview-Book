# 1589. 所有排列中的最大和

[力扣中国站原题](https://leetcode.cn/problems/maximum-sum-obtained-of-any-permutation/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1501-1600.md)

任意重排数组，使所有查询闭区间和的总和尽可能大。

## 差分求每个位置权重，再按同序配对

用差分数组统计每个位置被请求覆盖的次数。把所有次数和值分别升序排列，再按位相乘后求和。

## 为什么成立

目标等于每个值乘所在位置的覆盖次数之和。若较大值占据较低权重，交换后增加量等于两个非负差值的乘积，因此同序配对最优。

## Python 3 实现

```python
from itertools import accumulate


class Solution:
    def maxSumRangeQuery(self, nums, requests):
        diff = [0] * (len(nums) + 1)
        for l, r in requests:
            diff[l] += 1
            diff[r + 1] -= 1
        freq = sorted(accumulate(diff[:-1]))
        return sum(x * y for x, y in zip(sorted(nums), freq)) % 1000000007
```

时间为 O(q+n log n)，辅助空间为 O(n)。

## 边界与验证

差分结束标记要写在右端点后一格。没有请求覆盖的位置权重为零。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 前缀和 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
