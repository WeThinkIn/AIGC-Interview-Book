# 2251. 花期内花的数目

[力扣中国站原题](https://leetcode.cn/problems/number-of-flowers-in-full-bloom/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2201-2300.md)

每朵花在一个闭区间内开放，求每位访客到达时正在开放的花数。

## 已开始数减去已结束数

分别排序开放时间和结束时间。对每个时刻，计算不晚于它开始的花数，减去严格早于它结束的花数。

## 为什么成立

提前结束的花一定已经开始，属于第一项的一部分。从所有开始过的花中移除这一部分，恰好留下当前仍在花期的花。

## Python 3 实现

```python
from bisect import bisect_left, bisect_right


class Solution:
    def fullBloomFlowers(self, flowers, people):
        starts = sorted(x for x, y in flowers)
        ends = sorted(y for x, y in flowers)
        return [bisect_right(starts, t) - bisect_left(ends, t) for t in people]
```

时间为 O((n + q) log(n+1))，辅助空间为 O(n)，不含输出。

## 边界与验证

开始和结束当天都算开放，因此开始使用右二分，结束使用左二分。访客的原顺序保持不变。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 二分查找 · 有序集合

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
