# 238. 除了自身以外数组的乘积

[中国站原题](https://leetcode.cn/problems/product-of-array-except-self/) · 普通数组 · 中等 · [Python 3 源码](solution.py) · [题单](../../README.md)

[本题判题记录](https://leetcode.cn/problems/product-of-array-except-self/submissions/764027537/)已核对 25/25 个用例。运行时间 23 ms，击败 **74.50%**，内存 25.1 MB，击败 69.79%。 [查看同语言对比](../../官方判题.md)

对每个位置求其他元素的乘积，不使用除法。

## 将左右两侧的积相乘

第一次从左向右，把当前位置之前的乘积写进输出数组。第二次从右向左，用一个变量保存严格位于当前位置右边的乘积。先相乘，再把当前元素加入后缀。

## 为什么成立

左右两段互不重叠，它们的并集恰为除当前项之外的全部位置。空段乘积为 1，两个端点自然适用。

## Python 3

```python
class Solution:
    def productExceptSelf(self, nums: list[int]) -> list[int]:
        result = [1] * len(nums)
        for i in range(1, len(nums)):
            result[i] = result[i - 1] * nums[i - 1]
        suffix = 1
        for i in range(len(nums) - 1, -1, -1):
            result[i] *= suffix
            suffix *= nums[i]
        return result
```

时间为 O(n)，辅助空间为 O(1) 不含输出。

## 边界与验证

遇到一个或多个零都无需特判。后缀变量若提前更新，会把本应排除的元素乘进答案。

本地已核对 2 组公开输入和 45 组补充用例。已核对力扣中国站的判题结果。 [核对记录](verification.json)

[上一题 · 轮转数组](../0189-rotate-array/README.md) · [下一题 · 缺失的第一个正数](../0041-first-missing-positive/README.md)
