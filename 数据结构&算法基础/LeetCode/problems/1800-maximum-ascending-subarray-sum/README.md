# 1800. 最大升序子数组和

[力扣中国站原题](https://leetcode.cn/problems/maximum-ascending-subarray-sum/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1701-1800.md)

求正整数数组中严格递增的连续子数组的最大和。

## 扫描并累加极大严格递增段

若当前数大于前一项，就把它累加到当前段。否则从当前数重新计和，每一步都更新最大值。

## 为什么成立

所有数为正，所以固定右端点时，能向左延长的递增区间一定有更大的和。扫描保留的正是以当前项结尾的最长递增段。

## Python 3 实现

```python
class Solution:
    def maxAscendingSum(self, nums):
        prev = cur = best = 0
        for x in nums:
            cur = cur + x if x > prev else x
            best = max(cur, best)
            prev = x
        return best
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

相等也会截断递增段。完全递减时最优段只有一个数。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
