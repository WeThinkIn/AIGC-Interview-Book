# 2426. 满足不等式的数对数目

[力扣中国站原题](https://leetcode.cn/problems/number-of-pairs-satisfying-inequality/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2401-2500.md)

统计下标先后有序的数对，使第一个数组的两项差值不超过第二个数组对应差值加给定偏移。

## 差值压缩后用树状数组统计前缀频数

定义每个位置的新值为两数组在该位置的差。枚举右端点，用树状数组查此前有多少新值不大于当前新值加偏移，查完再登记当前值。

## 为什么成立

将原不等式按相同下标移项，就得到新数组上的单侧上界条件。树状数组只包含更早下标，按值域查询前缀和即可同时满足顺序与数值两个条件。

## Python 3 实现

```python
from bisect import bisect_left, bisect_right


class Solution:
    def numberOfPairs(self, nums1, nums2, diff):
        data = [x - y for x, y in zip(nums1, nums2)]
        values = sorted(set(data))
        n = len(values)
        bit = [0] * (n + 1)
        total = 0
        for x in data:
            j = bisect_right(values, x + diff)
            while j:
                total += bit[j]
                j -= j & -j
            j = bisect_left(values, x) + 1
            while j <= n:
                bit[j] += 1
                j += j & -j
        return total
```

时间为 O(n log n)，辅助空间为 O(n)。

## 边界与验证

偏移可为负数。查上界用右二分以包括相等的数，重复值需要按频数累加。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树状数组 · 线段树 · 数组 · 二分查找

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
