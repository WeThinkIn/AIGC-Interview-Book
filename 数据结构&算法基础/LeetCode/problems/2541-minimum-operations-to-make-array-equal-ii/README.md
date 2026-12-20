# 2541. 使数组中所有元素相等的最小操作数 II

[力扣中国站原题](https://leetcode.cn/problems/minimum-operations-to-make-array-equal-ii/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2501-2600.md)

每次在两个位置之间转移 k，求把一个数组变为另一个的最少次数。

## 平衡可整除的盈余与缺口

检查每个差值是否为 k 的倍数、所有差值的总和是否为零，再将正差总额除以 k。

## 为什么成立

一次操作至多消去 k 的正差。若两项检查通过，每次从一个有盈余的位置向一个有缺口的位置转移 k 就能达到下界。

## Python 3 实现

```python
class Solution:
    def minOperations(self, nums1, nums2, k):
        if not k:
            return 0 if nums1 == nums2 else -1
        balance = cost = 0
        for x, y in zip(nums1, nums2):
            d = x - y
            if d % k:
                return -1
            balance += d
            if d > 0:
                cost += d
        return cost // k if balance == 0 else -1
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

步长为零时数组不能改变，直接检查是否相等。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
