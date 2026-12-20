# 976. 三角形的最大周长

[力扣中国站原题](https://leetcode.cn/problems/largest-perimeter-triangle/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0901-1000.md)

从正数数组选出三边组成面积为正的三角形，求最大周长。

## 按最长边递减尝试相邻三条边

升序排列后从右向左枚举最长边，取前面紧邻的两条边检查三角形不等式。

## 为什么成立

固定最长边时，最接近的两条较短边之和最大，若它们都无法成三角形，换成更短边也无效。候选周长递减，首个可行结果即最大。

## Python 3 实现

```python
class Solution:
    def largestPerimeter(self, nums):
        nums.sort()
        for i in range(len(nums) - 1, 1, -1):
            a, b, c = nums[i - 2], nums[i - 1], nums[i]
            if a + b > c:
                return a + b + c
        return 0
```

时间为 O(n log n)，辅助空间为 O(n)，含排序临时空间。

## 边界与验证

两短边之和等于最长边时面积为零，不符合条件。无可行三元组返回零。

本地通过 2 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 数学 · 多边形

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
