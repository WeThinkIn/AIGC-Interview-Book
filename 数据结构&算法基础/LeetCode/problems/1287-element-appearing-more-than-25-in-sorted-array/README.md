# 1287. 有序数组中出现次数超过25%的元素

[力扣中国站原题](https://leetcode.cn/problems/element-appearing-more-than-25-in-sorted-array/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1201-1300.md)

给定有序数组，找出唯一一个出现次数严格超过四分之一的值。

## 用三个四分位点定位高频元素

只取四分之一、二分之一、四分之三下标处的数，再用左右二分边界计算真实频次。

## 为什么成立

相同值在有序数组中连续出现。不包含任何采样位置的连续段至多有 ⌊n/4⌋ 个位置，因此目标值必覆盖至少一个采样点。

## Python 3 实现

```python
from bisect import bisect_left, bisect_right


class Solution:
    def findSpecialInteger(self, arr):
        n = len(arr)
        for i in (n // 4, n // 2, 3 * n // 4):
            v = arr[i]
            if bisect_right(arr, v) - bisect_left(arr, v) > n // 4:
                return v
```

时间为 O(log(n+1))，辅助空间为 O(1)。

## 边界与验证

频次必须严格超过四分之一。短数组的采样下标可能重合，重复检查不会影响结果。

本地通过 2 组公开输入和 68 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
