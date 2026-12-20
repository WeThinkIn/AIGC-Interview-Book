# 704. 二分查找

[力扣中国站原题](https://leetcode.cn/problems/binary-search/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0701-0800.md)

[本题判题记录](https://leetcode.cn/problems/binary-search/submissions/764154226/)已核对 47/47 个用例。运行时间 0 ms，击败 **100.00%**，内存 20.4 MB，击败 17.15%。 [查看同语言对比](../../官方判题.md)

在严格递增数组中定位目标，找不到时返回负一。

## 二分查找首个不小于目标的位置

用二分法寻找左插入点，最后只核对该位置的值是否等于目标。

## 为什么成立

插入点之前全都更小。若插入点已经更大，后面只会更大，目标不可能再出现。

## Python 3 实现

```python
from bisect import bisect_left


class Solution:
    def search(self, nums, target):
        i = bisect_left(nums, target)
        return i if i < len(nums) and nums[i] == target else -1
```

时间为 O(log n)，辅助空间为 O(1)。

## 边界与验证

目标大于最后一项时插入点等于数组长度，访问前要检查边界。

本地通过 2 组公开输入和 45 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组 · 二分查找

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
