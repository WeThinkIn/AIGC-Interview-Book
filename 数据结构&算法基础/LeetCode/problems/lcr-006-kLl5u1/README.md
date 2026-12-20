# LCR 006. 两数之和 II - 输入有序数组

[力扣中国站原题](https://leetcode.cn/problems/kLl5u1/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

在升序数组里找到和为目标值的两个不同位置，返回从零开始的两个下标。

## 利用升序条件从两端排除下标

将最小值与最大值相加。和偏小时移动左端，偏大时移动右端，命中目标时直接返回。

## 为什么成立

和偏小意味着左端与其他任何数配对都达不到目标，同理，和偏大时右端不可能参与可行答案。

## Python 3 实现

```python
class Solution:
    def twoSum(self, numbers, target):
        i, j = 0, len(numbers) - 1
        while i < j:
            total = numbers[i] + numbers[j]
            if total == target:
                return [i, j]
            if total < target:
                i += 1
            else:
                j -= 1
        return []
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

LCR 006 返回从零开始的下标。即便两个值相同，也必须选两个不同的位置。

本地通过 3 组公开输入和 95 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 双指针 · 二分查找

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
