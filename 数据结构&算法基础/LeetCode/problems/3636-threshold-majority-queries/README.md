# 3636. 查询超过阈值频率最高元素

[力扣中国站原题](https://leetcode.cn/problems/threshold-majority-queries/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/3601-3700.md)

多次查询指定区间内频率最高且达到阈值的元素，频率相同选最小值，达不到则返回负一。

## 预处理整块众数，查询时只补查两端的值

把数组分成长度 B 的块，预处理每个连续整块区间的最小众数，并记录每个值的全部出现位置。查询时只检查中间整块众数及两边零散位置出现的值。

## 为什么成立

一个未在两端出现的值在完整区间中的次数不变，因此无法超过中间整块的最小众数。对候选值的位置表二分求出精确次数，就能判定排名和阈值。

## Python 3 实现

```python
from bisect import bisect_left, bisect_right
from math import isqrt


class Solution:
    def subarrayMajority(self, nums, queries):
        n = len(nums)
        width = max(1, min(n, 2 * n // isqrt(len(queries))))
        positions = {}
        for i, v in enumerate(nums):
            positions.setdefault(v, []).append(i)
        modes = []
        for start in range(0, n, width):
            freq = {}
            best = 0
            candidate = None
            row = {}
            for j in range(start, n):
                x = nums[j]
                value = freq[x] = freq.get(x, 0) + 1
                if value > best or value == best and x < candidate:
                    best, candidate = value, x
                if (j + 1) % width == 0:
                    row[j + 1] = candidate
            modes.append(row)
        out = []
        for lo, hi, threshold in queries:
            left = (lo + width - 1) // width * width
            right = (hi + 1) // width * width
            if left < right:
                options = set(nums[lo:left])
                options.update(nums[right : hi + 1])
                options.add(modes[left // width][right])
            else:
                options = set(nums[lo : hi + 1])
            best = threshold - 1
            winner = -1
            for x in options:
                ids = positions[x]
                if len(ids) < best:
                    continue
                count = bisect_right(ids, hi) - bisect_left(ids, lo)
                if count > best or count == best and x < winner:
                    best, winner = count, x
            out.append(winner)
        return out
```

时间为 O(n²/B+qB log n)，辅助空间为 O(n+(n/B)²)。

## 边界与验证

查询可能不含任何完整块，这时直接检查区间内的不同值。阈值是最低次数，不表示过半。q 为查询数。

本地通过 2 组公开输入和 180 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 二分查找 · 分治

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
