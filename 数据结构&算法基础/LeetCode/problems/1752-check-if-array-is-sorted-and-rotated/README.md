# 1752. 检查数组是否经排序和轮转得到

[力扣中国站原题](https://leetcode.cn/problems/check-if-array-is-sorted-and-rotated/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1701-1800.md)

判断数组是否能由非递减数组经过若干次轮转得到。

## 检查环上严格下降的边数

把末尾与开头相连，统计前一个元素大于当前元素的位置，出现第二个就返回假。

## 为什么成立

非递减序列首尾相接后只有接缝可能下降，轮转不改变这些边。反过来，在唯一下降处切开环即可得到非递减序列。

## Python 3 实现

```python
class Solution:
    def check(self, nums):
        falls = 0
        for i, x in enumerate(nums):
            if nums[i - 1] > x:
                falls += 1
                if falls > 1:
                    return False
        return True
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

相等不算下降。完全没有下降时所有数相同。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
