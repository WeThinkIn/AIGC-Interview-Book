# 2025. 分割数组的最多方案数

[力扣中国站原题](https://leetcode.cn/problems/maximum-number-of-ways-to-partition-an-array/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2001-2100.md)

至多将一项改为 k，求修改后左右两段和相等的切点最多有几个。

## 按被替换位置拆分切点左右的差值频次

先以左和减右和作为各切点的差值。遍历替换位置时，用两张频次表分别保留切点在该位置之前和之后的差值。每步统计能被当前改变量抵消的两类差。

## 为什么成立

切点在替换元素前时，改变量加到右侧，因此原差须等于改变量。切点在元素后时，改变量加到左侧，原差必须为其相反数。两类互斥，扫过元素后移动一个切点即可保持划分。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def waysToPartition(self, nums, k):
        total = sum(nums)
        right = Counter()
        prefix = 0
        for i in range(len(nums) - 1):
            prefix += nums[i]
            right[2 * prefix - total] += 1
        best = right[0]
        left = Counter()
        prefix = 0
        for i, x in enumerate(nums):
            delta = k - x
            best = max(best, left[delta] + right[-delta])
            if i + 1 < len(nums):
                prefix += x
                gap = 2 * prefix - total
                right[gap] -= 1
                left[gap] += 1
        return best
```

时间为 O(n) 期望，辅助空间为 O(n)。

## 边界与验证

还要计算完全不修改时的零差切点数量。不能将空前缀或空后缀作为一段。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 计数 · 枚举

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
