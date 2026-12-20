# 2447. 最大公因数等于 K 的子数组数目

[力扣中国站原题](https://leetcode.cn/problems/number-of-subarrays-with-gcd-equal-to-k/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2401-2500.md)

统计最大公约数恰好等于 k 的非空连续子数组。

## 按当前后缀的最大公约数合并计数

遇到不能被 k 整除的数就清空历史。其他数除以 k 后，只需统计最大公约数为一的子数组。合并上轮各后缀与新值的公约数，再加入单个元素。

## 为什么成立

以当前下标结束的子数组要么是当前单项，要么来自旧后缀追加一个数。公约数相同的旧后缀追加后仍相同，可以合并计数。延长后缀时公约数若变小，至少减半，因此只有对数种状态。

## Python 3 实现

```python
from math import gcd


class Solution:
    def subarrayGCD(self, nums, k):
        groups = {}
        ans = 0
        for x in nums:
            if x % k:
                groups = {}
                continue
            x //= k
            updated = {x: 1}
            for old, c in groups.items():
                g = gcd(old, x)
                updated[g] = updated.get(g, 0) + c
            ans += updated.get(1, 0)
            groups = updated
        return ans
```

时间为 O(n log²(U+1))，U 为最大元素，辅助空间为 O(log(U+1))。

## 边界与验证

必须把同一公约数对应的后缀数量相加。遇到单项正好等于 k 时，也要计入长度一的区间。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 数学 · 数论

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
