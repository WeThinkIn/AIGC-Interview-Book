# 2333. 最小差值平方和

[力扣中国站原题](https://leetcode.cn/problems/minimum-sum-of-squared-difference/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2301-2400.md)

两数组分别有若干次加一或减一机会，求对应元素差的平方和最小值。

## 分层削减最大的绝对差

汇总每种绝对差的数量，按从大到小的顺序，把当前最大的整组差一起降到下一档。预算不够完成一档时，让组内各项均摊剩余次数。

## 为什么成立

从 x 降到 x−1 能使平方和减少 2x−1，差越大收益越高。两边的操作都能使同一项差减少一，故预算可以合并。按最大收益逐层处理恰好实现最优分配。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def minSumSquareDiff(self, nums1, nums2, k1, k2):
        freq = Counter(abs(x - y) for x, y in zip(nums1, nums2))
        k = k1 + k2
        if sum(x * c for x, c in freq.items()) <= k:
            return 0
        levels = sorted(freq, reverse=True)
        levels.append(0)
        count = 0
        for i, x in enumerate(levels):
            count += freq[x]
            cost = (x - levels[i + 1]) * count
            if k < cost:
                q, r = divmod(k, count)
                y = x - q
                return (
                    (count - r) * y * y
                    + r * (y - 1) ** 2
                    + sum(v * v * freq[v] for v in levels[i + 1 :])
                )
            k -= cost
```

时间为 O(n + d log(d+1))，d 为不同绝对差数，辅助空间为 O(d)。

## 边界与验证

预算足以把所有差变成零时直接返回零。剩余次数不必用完，最后不完整的一层有部分元素会再少一。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 二分查找 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
