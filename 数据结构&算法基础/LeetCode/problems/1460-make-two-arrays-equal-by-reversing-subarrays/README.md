# 1460. 通过翻转子数组使两个数组相等

[力扣中国站原题](https://leetcode.cn/problems/make-two-arrays-equal-by-reversing-subarrays/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1401-1500.md)

判断能否通过任意次数翻转连续子数组把一个数组变成另一个。

## 用相邻交换刻画可达排列

统计两个数组每种数值的个数，直接判断两张计数表是否相同。

## 为什么成立

翻转不会改变元素频次。反过来，翻转长度为二的区间就是交换相邻元素，通过相邻交换可以把相同多重集合排列成任意目标次序。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def canBeEqual(self, target, arr):
        return Counter(target) == Counter(arr)
```

时间为 O(n) 期望，辅助空间为 O(u)，u 为不同数值个数。

## 边界与验证

出现次数也必须相等，只比较不同值的集合会遗漏重复元素。

本地通过 3 组公开输入和 82 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
