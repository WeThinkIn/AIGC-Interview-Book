# LCR 007. 三数之和

[力扣中国站原题](https://leetcode.cn/problems/1fGaJU/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

找出和为零的所有不同三元组，三个下标不能重复。

## 固定首项，再用左右指针消去候选

排序后枚举第一个值 a。另两个值从剩余区间的两端选取。总和偏小就跳过当前左值，偏大就跳过右值，恰好为零时记下并跳过两侧相同值。

## 为什么成立

由于区间有序，和偏小时换成更小的右值只会更小，所以当前左值不可能再产生答案。对称地可以排除右值。用可达最小和、最大和还可提前终止或跳过这一轮。

## Python 3 实现

```python
class Solution:
    def threeSum(self, nums: list[int]) -> list[list[int]]:
        nums.sort()
        triples = []
        for i in range(len(nums) - 2):
            a = nums[i]
            if i and nums[i - 1] == a:
                continue
            if a + nums[i + 1] + nums[i + 2] > 0:
                break
            if a + nums[-1] + nums[-2] < 0:
                continue
            lo, hi = i + 1, len(nums) - 1
            while lo < hi:
                b, c = nums[lo], nums[hi]
                total = a + b + c
                if total == 0:
                    triples.append([a, b, c])
                if total <= 0:
                    while lo < hi and nums[lo] == b:
                        lo += 1
                if total >= 0:
                    while lo < hi and nums[hi] == c:
                        hi -= 1
        return triples
```

时间为 O(n²)，辅助空间为 O(n) 的排序工作区。

## 边界与验证

要求按值去重。三个零可以构成一个答案，排序前去掉所有重复数字会漏解。代码会修改输入顺序。

本地通过 3 组公开输入和 45 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 双指针 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
