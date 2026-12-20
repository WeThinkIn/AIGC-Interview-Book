# LCR 068. 搜索插入位置

[力扣中国站原题](https://leetcode.cn/problems/N6YdxV/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

在升序数组中找到目标下标。若目标不存在，返回保持顺序时应该插入的位置。

## 找第一个不小于目标的位置

借助 bisect_left 在半开区间二分。小于目标的元素落在答案左侧，不小于目标的元素落在答案及其右侧。

## 为什么成立

返回位置之前的值都比目标小，之后都大于或等于目标。若目标存在，该位置恰好是第一次出现的位置，若不存在，它就是唯一的有序插入边界。

## Python 3 实现

```python
from bisect import bisect_left


class Solution:
    def searchInsert(self, nums, target):
        return bisect_left(nums, target)
```

时间为 O(log n)，辅助空间为 O(1)。

## 边界与验证

目标大于最大值时答案是数组长度。只需返回位置，无需真的插入并移动后缀。

本地通过 5 组公开输入和 45 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 二分查找

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
