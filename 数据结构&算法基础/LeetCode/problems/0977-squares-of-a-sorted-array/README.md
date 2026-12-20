# 977. 有序数组的平方

[力扣中国站原题](https://leetcode.cn/problems/squares-of-a-sorted-array/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0901-1000.md)

给定非递减的有符号整数数组，返回平方后的非递减数组。

## 从两端比较绝对值并倒序填入平方

保留尚未写入的左右端点。左端的相反数大于右端时取左端，否则取右端，把平方放入结果末尾。

## 为什么成立

任意区间内绝对值最大的元素必在最小值或最大值处。每轮选择其中较大者，剩余部分仍是有序区间。

## Python 3 实现

```python
class Solution:
    def sortedSquares(self, nums):
        out = [0] * len(nums)
        i, j = 0, len(nums) - 1
        for k in range(j, -1, -1):
            if -nums[i] > nums[j]:
                out[k] = nums[i] * nums[i]
                i += 1
            else:
                out[k] = nums[j] * nums[j]
                j -= 1
        return out
```

时间为 O(n)，辅助空间为 O(1)，不含输出。

## 边界与验证

全部为负时自然从左端取，全部非负时从右端取。绝对值相等时任选一侧。

本地通过 2 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 双指针 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
