# 16. 最接近的三数之和

[力扣中国站原题](https://leetcode.cn/problems/3sum-closest/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0001-0100.md)

[本题判题记录](https://leetcode.cn/problems/3sum-closest/submissions/764033414/)已核对 110/110 个用例。运行时间 5 ms，击败 **89.05%**，内存 19.2 MB，击败 45.96%。 [查看同语言对比](../../官方判题.md)

选择三个不同位置，使其和与目标的距离最小，返回这个和。

## 用最小和与最大和缩小双指针范围

先排序。固定第一项后，计算余下两项能得到的上下界。目标在区间内时，从两端向中间移动，每次保留迄今最接近目标的和。

## 为什么成立

和偏小时，固定左端再缩小右端只会离目标更远，因而可以淘汰当前左端。和偏大时同理。最小和也随首项单调增加，一旦不小于目标即可结束。

## Python 3 实现

```python
class Solution:
    def threeSumClosest(self, nums: list[int], target: int) -> int:
        nums.sort()
        best = sum(nums[:3])
        n = len(nums)
        for i in range(n - 2):
            if i and nums[i] == nums[i - 1]:
                continue
            x = nums[i]
            lower = x + nums[i + 1] + nums[i + 2]
            if lower >= target:
                return lower if lower - target < abs(best - target) else best
            upper = x + nums[-1] + nums[-2]
            if upper <= target:
                if target - upper < abs(best - target):
                    best = upper
                continue
            left, right = i + 1, n - 1
            while left < right:
                value = x + nums[left] + nums[right]
                if abs(value - target) < abs(best - target):
                    best = value
                if value < target:
                    left += 1
                elif value > target:
                    right -= 1
                else:
                    return value
        return best
```

时间为 O(n²)，辅助空间为 O(n) 排序工作区。

## 边界与验证

返回的是三个数的和。排序会改变输入顺序，重复值仍可来自不同位置。

本地通过 2 组公开输入和 100 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组 · 双指针 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
