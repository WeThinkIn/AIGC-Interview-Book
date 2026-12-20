# 2234. 花园的最大总美丽值

[力扣中国站原题](https://leetcode.cn/problems/maximum-total-beauty-of-the-gardens/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2201-2300.md)

有限新花可分给各花园，得分由达标花园数量和未达标花园的最低花数共同决定，求最高分。

## 枚举完善花园数并单向移动补齐边界

排序后从右向左逐个补足最接近目标的花园。对留下的前缀，用前缀和求把最少的 j 个花园补到第 j 个高度的费用，预算不足就缩小 j，最后把余量均分。

## 为什么成立

固定达标数量时，把原本较多的花园补满并把较少的补到最低标准，所需新增量不会多于反向安排。剩余预算越少，能补齐的前缀只会缩短，均分后得到当前未达标部分能达到的最大下界。

## Python 3 实现

```python
from bisect import bisect_left
from itertools import accumulate


class Solution:
    def maximumBeauty(self, flowers, newFlowers, target, full, partial):
        flowers.sort()
        n = len(flowers)
        m = bisect_left(flowers, target)
        prefix = list(accumulate(flowers[:m], initial=0))
        j = m
        best = 0
        for i in range(m, -1, -1):
            if newFlowers < 0:
                break
            value = (n - i) * full
            if i:
                j = min(j, i)
                while j > 1 and flowers[j - 1] * j - prefix[j] > newFlowers:
                    j -= 1
                level = min(target - 1, (prefix[j] + newFlowers) // j)
                value += level * partial
            best = max(best, value)
            if i:
                newFlowers -= target - flowers[i - 1]
        return best
```

时间为 O(n log n)，辅助空间为 O(n)。

## 边界与验证

未达标部分的最低值必须截在目标减一。全达标时第二项应为零，同时要保留故意少补满一个花园的可能。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 双指针 · 二分查找

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
