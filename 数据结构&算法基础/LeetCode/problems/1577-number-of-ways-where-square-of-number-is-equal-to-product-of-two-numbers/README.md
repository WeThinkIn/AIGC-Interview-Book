# 1577. 数的平方等于两数乘积的方法数

[力扣中国站原题](https://leetcode.cn/problems/number-of-ways-where-square-of-number-is-equal-to-product-of-two-numbers/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1501-1600.md)

统计一种数组中某数的平方等于另一数组中两个不同位置的乘积的三元组总数。

## 枚举平方根和较小乘数并查询频次

分别统计频次。固定被平方的数 x，枚举不大于 x 的乘数，整除后查另一个乘数的出现次数。交换两数组角色再算一遍。

## 为什么成立

所有值为正，若两个乘数不等，较小者严格小于 x，较大者严格大于 x，故只从小的一侧枚举即可。相等时只能选两个值均为 x 的不同位置。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def numTriplets(self, nums1, nums2):
        a, b = Counter(nums1), Counter(nums2)

        def solve(first, second):
            total = 0
            for x, f in first.items():
                square = x * x
                for y, g in second.items():
                    if y > x:
                        continue
                    z, r = divmod(square, y)
                    if r:
                        continue
                    if y == z:
                        total += f * g * (g - 1) // 2
                    else:
                        total += f * g * second[z]
            return total

        return solve(a, b) + solve(b, a)
```

时间为 O(n+m+uv) 期望，u 和 v 为两数组不同值数，辅助空间为 O(u+v)。

## 边界与验证

相同乘数用组合数，不能把同一下标配给自己。两类三元组需分别累计。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 数学 · 双指针

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
