# 1685. 有序数组中差绝对值之和

[力扣中国站原题](https://leetcode.cn/problems/sum-of-absolute-differences-in-a-sorted-array/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1601-1700.md)

对非递减数组每项计算它到所有其他项的绝对差之和。

## 用左右前缀和消除绝对值

维护当前元素之前的前缀和。左侧用当前值减元素，包含自身的右侧用元素减当前值，分别汇总再合并。

## 为什么成立

排序已保证每一侧差值符号确定。左侧为 ix−前缀和，右侧为总和减前缀和再减 (n−i)x，两项相加得到代码公式。

## Python 3 实现

```python
class Solution:
    def getSumAbsoluteDifferences(self, nums):
        n = len(nums)
        total = sum(nums)
        left = 0
        ans = []
        for i, x in enumerate(nums):
            ans.append(x * (2 * i - n) + total - 2 * left)
            left += x
        return ans
```

时间为 O(n)，辅助空间为 O(1)，不含输出。

## 边界与验证

当前值与自身的差为零，因此可归入右半边。重复值之间贡献也为零。

本地通过 2 组公开输入和 66 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 数学 · 前缀和

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
