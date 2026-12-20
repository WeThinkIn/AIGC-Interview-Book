# 1356. 根据数字二进制下 1 的数目排序

[力扣中国站原题](https://leetcode.cn/problems/sort-integers-by-the-number-of-1-bits/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1301-1400.md)

按二进制表示中 1 的个数升序排列整数。若个数相同，按数值升序排列。

## 将置位数和原值组合为排序键

给每个元素计算一次置位数，组成以置位数优先的二元组排序键。

## 为什么成立

二元组比较先看第一项，遇到相同置位数才查看数值，恰好给出所要求的顺序。

## Python 3 实现

```python
class Solution:
    def sortByBits(self, arr):
        return sorted(arr, key=lambda x: (x.bit_count(), x))
```

时间为 O(n log n)，辅助空间为 O(n)。

## 边界与验证

零的置位数为零。相同元素需要全部保留。

本地通过 2 组公开输入和 84 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 数组 · 计数 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
