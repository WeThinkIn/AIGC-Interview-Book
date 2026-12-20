# 2149. 按符号重排数组

[力扣中国站原题](https://leetcode.cn/problems/rearrange-array-elements-by-sign/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2101-2200.md)

正负数数量相同，要求正数在前、正负交替，并保持同号元素原来的相对顺序。

## 分别写入偶数位和奇数位

为正数和负数各维护一个写入位置，初值分别为零和一。按原顺序读取，写入对应位置后将该位置加二。

## 为什么成立

偶数位和奇数位互不相交，数量分别等于正数和负数的数量。同号元素按遇到顺序写入递增的位置，因而结果交替且稳定。

## Python 3 实现

```python
class Solution:
    def rearrangeArray(self, nums):
        ans = [0] * len(nums)
        p, q = 0, 1
        for x in nums:
            if x > 0:
                ans[p] = x
                p += 2
            else:
                ans[q] = x
                q += 2
        return ans
```

时间为 O(n)，辅助空间为 O(1)，不计结果数组。

## 边界与验证

题目保证不含零，两种符号数量相等，无需额外处理剩余元素。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 双指针 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
