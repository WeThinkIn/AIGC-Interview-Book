# 2164. 对奇偶下标分别排序

[力扣中国站原题](https://leetcode.cn/problems/sort-even-and-odd-indices-independently/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2101-2200.md)

将偶数下标上的值升序排列，奇数下标上的值降序排列。

## 对两个步长为二的切片独立排序

分别提取从零和一开始、步长为二的切片，按指定顺序排序，再写回原切片。

## 为什么成立

两个切片不交且覆盖全部下标。排序改变的是各自内部的顺序，不会改变另一类下标的值。

## Python 3 实现

```python
class Solution:
    def sortEvenOdd(self, nums):
        nums[::2] = sorted(nums[::2])
        nums[1::2] = sorted(nums[1::2], reverse=True)
        return nums
```

时间为 O(n log n)，辅助空间为 O(n)。

## 边界与验证

数组长度为奇数时偶数位多一个，切片自动保留正确长度。该写法会修改输入数组。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
