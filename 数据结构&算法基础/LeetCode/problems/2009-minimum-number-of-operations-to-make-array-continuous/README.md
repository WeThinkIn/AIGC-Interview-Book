# 2009. 使数组连续的最少操作数

[力扣中国站原题](https://leetcode.cn/problems/minimum-number-of-operations-to-make-array-continuous/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2001-2100.md)

每次可任意替换一个元素，求使数组恰好包含一段互异连续整数的最少操作次数。

## 在去重有序表中找宽度不超过 n−1 的最多元素

排序去重后依次尝试把历史最佳保留长度扩大一。若新窗口的最大值与最小值相差至少 n，就将左端右移一位使纪录长度不变。

## 为什么成立

目标含 n 个连续值，能保留的元素至多是某个跨度小于 n 的区间内不同值的数量，缺口均可通过替换补齐。每增加一个右端点，历史最佳长度至多增加一，检查这一种更长窗口就足够。

## Python 3 实现

```python
class Solution:
    def minOperations(self, nums):
        a = sorted(set(nums))
        left = 0
        for i, x in enumerate(a):
            if x - a[left] >= len(nums):
                left += 1
        return len(nums) - len(a) + left
```

时间为 O(n log n)，辅助空间为 O(n)。

## 边界与验证

计算允许的跨度时使用原数组长度。最后一个窗口未必可行，但其长度等于此前实现过的最大长度。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 二分查找 · 滑动窗口

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
