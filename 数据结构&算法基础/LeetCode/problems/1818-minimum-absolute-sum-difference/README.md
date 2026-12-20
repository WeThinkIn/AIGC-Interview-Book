# 1818. 绝对差值和

[力扣中国站原题](https://leetcode.cn/problems/minimum-absolute-sum-difference/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1801-1900.md)

允许用第一数组的任一已有值替换其中一个位置，求与第二数组的最小绝对差之和。

## 在有序候选中查找每次替换的最大收益

累加原始绝对差。在第一数组的有序去重值中二分目标值，分别检查左右最近值能让原差值减少多少，保留最大收益。

## 为什么成立

一次替换仅改变一项，选择与目标最近的值就是使该项代价最小的做法。全局只允许一次，故从总和扣去最大的单项降幅即可。

## Python 3 实现

```python
from bisect import bisect_left


class Solution:
    def minAbsoluteSumDiff(self, nums1, nums2):
        order = sorted(set(nums1))
        total = save = 0
        for x, y in zip(nums1, nums2):
            d = abs(x - y)
            total += d
            if d <= save:
                continue
            i = bisect_left(order, y)
            if i < len(order):
                save = max(save, d - order[i] + y)
            if i:
                save = max(save, d - y + order[i - 1])
        return (total - save) % 1000000007
```

时间为 O(n log n)，辅助空间为 O(n)。

## 边界与验证

下标在首尾时可能只有一侧候选。总差和节省量比较完毕后再取模。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 二分查找 · 有序集合 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
