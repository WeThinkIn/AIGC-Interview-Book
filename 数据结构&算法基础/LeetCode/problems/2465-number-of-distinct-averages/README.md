# 2465. 不同的平均值数目

[力扣中国站原题](https://leetcode.cn/problems/number-of-distinct-averages/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2401-2500.md)

每轮删除剩余最小数和最大数并记录它们的平均值，求最终有多少种不同平均值。

## 排序后用首尾配对和代替平均值

先将数组升序排列，按从两端向中间的顺序取数对，将每对元素的和加入集合。

## 为什么成立

排序后的第 i 个和倒数第 i 个元素就是第 i 轮的最小值与最大值。所有平均值的分母相同，和相等恰好表示平均值相等。

## Python 3 实现

```python
class Solution:
    def distinctAverages(self, nums):
        nums.sort()
        return len({nums[i] + nums[-i - 1] for i in range(len(nums) // 2)})
```

时间为 O(n log n)，辅助空间为 O(n)。

## 边界与验证

输入长度为偶数，两端可以完全配对。用整数存储和即可处理半整数平均值。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 双指针 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
