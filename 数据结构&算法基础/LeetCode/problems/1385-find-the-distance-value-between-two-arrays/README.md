# 1385. 两个数组间的距离值

[力扣中国站原题](https://leetcode.cn/problems/find-the-distance-value-between-two-arrays/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1301-1400.md)

统计第一个数组中与第二个数组所有元素的距离都大于 d 的元素数。

## 二分查找禁止区间中的第一个候选

给第二个数组排序。对每个 x，二分查找第一个不小于 x−d 的数，看它是否超过 x+d。

## 为什么成立

二分位置之前的数都小于下界。若第一个候选已越过上界，则后续更大的数也不可能落在禁止区间中。

## Python 3 实现

```python
from bisect import bisect_left


class Solution:
    def findTheDistanceValue(self, arr1, arr2, d):
        a = sorted(arr2)
        ans = 0
        for x in arr1:
            i = bisect_left(a, x - d)
            ans += i == len(a) or a[i] > x + d
        return ans
```

时间为 O((m+n) log(m+1))，m 为第二个数组长度，辅助空间为 O(m)。

## 边界与验证

距离等于 d 也会使该元素不合格。第一个数组中的重复值逐次计数。

本地通过 3 组公开输入和 84 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 双指针 · 二分查找 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
