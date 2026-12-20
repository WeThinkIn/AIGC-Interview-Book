# 2148. 元素计数

[力扣中国站原题](https://leetcode.cn/problems/count-elements-with-strictly-smaller-and-greater-elements/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2101-2200.md)

统计数组中同时存在严格更小和严格更大元素的位置数。

## 扣除所有最小值与最大值

求全局最小值与最大值，从总长度中减去这两类元素的出现次数。

## 为什么成立

严格介于两个极值之间的每个元素都能以这两个极值作为见证。极值本身至少缺少一侧的见证，故只需排除它们。

## Python 3 实现

```python
class Solution:
    def countElements(self, nums):
        lo, hi = min(nums), max(nums)
        if lo == hi:
            return 0
        return len(nums) - nums.count(lo) - nums.count(hi)
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

所有数字相等时直接返回零，防止把同一类元素重复扣除。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 计数 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
