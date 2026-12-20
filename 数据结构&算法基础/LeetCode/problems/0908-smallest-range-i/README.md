# 908. 最小差值 I

[力扣中国站原题](https://leetcode.cn/problems/smallest-range-i/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0901-1000.md)

每个数可独立调整至多 k，求最终最大值和最小值之差的最小值。

## 分别收缩最大值与最小值

把原始跨度减去两端合计能收缩的 2k，并将下界截在零。

## 为什么成立

原最大值不能小于最大值减 k，原最小值不能大于最小值加 k。若两个界限交叠，所有数都能调到同一点，否则把其他数调进两端之间即可达到下界。

## Python 3 实现

```python
class Solution:
    def smallestRangeI(self, nums, k):
        return max(0, max(nums) - min(nums) - 2 * k)
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

全相等、单元素或跨度不超过 2k 时都返回零。

本地通过 3 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
