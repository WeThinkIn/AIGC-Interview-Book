# 2567. 修改两个元素的最小分数

[力扣中国站原题](https://leetcode.cn/problems/minimum-score-by-changing-two-elements/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2501-2600.md)

至多改动两个数，最小化数组中最大两数差与最小两数差之和。

## 保留去掉两个极端值后的最窄区间

取最小和最大的各三个数，比较舍弃两个小数、两边各一个、两个大数后的极差。把改动的数设为保留区间中已有的值。

## 为什么成立

任何方案都要保留至少 n 减二个原数，它们的最小可能跨度由排序后某个连续窗口达到。改动值与保留值重合又能让最小差为零，达到这个下界。

## Python 3 实现

```python
from heapq import nsmallest, nlargest


class Solution:
    def minimizeSum(self, nums):
        a, b, c = nsmallest(3, nums)
        x, y, z = nlargest(3, nums)
        return min(x - c, y - b, z - a)
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

只有三个数时能全部改成同一值。堆只保留固定三个候选。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
