# 35. 搜索插入位置

[中国站原题](https://leetcode.cn/problems/search-insert-position/) · 二分查找 · 简单 · [Python 3 源码](solution.py) · [题单](../../README.md)

[本题判题记录](https://leetcode.cn/problems/search-insert-position/submissions/764029584/)已核对 68/68 个用例。运行时间 0 ms，击败 **100.00%**，内存 19.8 MB，击败 45.08%。 [查看同语言对比](../../官方判题.md)

在升序数组中找到目标下标。若目标不存在，返回保持顺序时应该插入的位置。

## 找第一个不小于目标的位置

借助 bisect_left 在半开区间二分。小于目标的元素落在答案左侧，不小于目标的元素落在答案及其右侧。

## 为什么成立

返回位置之前的值都比目标小，之后都大于或等于目标。若目标存在，该位置恰好是第一次出现的位置，若不存在，它就是唯一的有序插入边界。

## Python 3

```python
from bisect import bisect_left


class Solution:
    def searchInsert(self, nums, target):
        return bisect_left(nums, target)
```

时间为 O(log n)，辅助空间为 O(1)。

## 边界与验证

目标大于最大值时答案是数组长度。只需返回位置，无需真的插入并移动后缀。

本地已核对 3 组公开输入和 45 组补充用例。已核对力扣中国站的判题结果。 [核对记录](verification.json)

[上一题 · N 皇后](../0051-n-queens/README.md) · [下一题 · 搜索二维矩阵](../0074-search-a-2d-matrix/README.md)
