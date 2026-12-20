# 1200. 最小绝对差

[力扣中国站原题](https://leetcode.cn/problems/minimum-absolute-difference/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1101-1200.md)

从互异的整数中找出绝对差最小的所有数对，按较小元素递增返回。

## 排序后只比较相邻元素

先升序排列。顺序计算相邻差，遇到更小的差就清空旧答案，差等于当前最小时追加数对。

## 为什么成立

非相邻元素之间至少夹着一个严格位于其间的值，它与任一端的差都更小。因此全局最小差只能出现在相邻项之间。

## Python 3 实现

```python
class Solution:
    def minimumAbsDifference(self, arr):
        arr.sort()
        pairs = []
        best = float("inf")
        for i in range(1, len(arr)):
            d = arr[i] - arr[i - 1]
            if d < best:
                best = d
                pairs = []
            if d == best:
                pairs.append([arr[i - 1], arr[i]])
        return pairs
```

时间为 O(n log n)，辅助空间为 O(n)，含排序临时空间。

## 边界与验证

输入至少有两个数。最小差数对可以共享端点，扫描时不能跳过下一组。

本地通过 3 组公开输入和 70 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
