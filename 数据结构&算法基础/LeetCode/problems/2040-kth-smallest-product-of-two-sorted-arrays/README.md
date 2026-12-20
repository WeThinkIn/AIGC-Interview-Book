# 2040. 两个有序数组的第 K 小乘积

[力扣中国站原题](https://leetcode.cn/problems/kth-smallest-product-of-two-sorted-arrays/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2001-2100.md)

两个有序数组各取一项，求按重数排列的第 k 小乘积。

## 先按符号划分排名，再二分正乘积的绝对值

分开保存负数的升序绝对值、正数和零的数量。先定位目标符号，负区间反转排名。对正绝对值二分阈值，每组利用递增的第一项和递减的第二项边界统计可行对数。

## 为什么成立

异号产生负数，任一为零产生零，其余产生正数，三个区间互不重叠。正因子乘积随两项单调，首个使累计数量达到所求排名的阈值就是目标绝对值。

## Python 3 实现

```python
from bisect import bisect_left, bisect_right


class Solution:
    def kthSmallestProduct(self, nums1, nums2, k):
        def split(a):
            l, r = bisect_left(a, 0), bisect_right(a, 0)
            return [-a[i] for i in range(l - 1, -1, -1)], a[r:], r - l

        an, ap, az = split(nums1)
        bn, bp, bz = split(nums2)
        neg = len(an) * len(bp) + len(ap) * len(bn)
        zeros = az * len(nums2) + bz * (len(nums1) - az)
        if neg < k <= neg + zeros:
            return 0
        if k <= neg:
            pairs = ((an, bp), (ap, bn))
            k = neg + 1 - k
            sign = -1
        else:
            pairs = ((an, bn), (ap, bp))
            k -= neg + zeros
            sign = 1
        pairs = [(a, b) if len(a) <= len(b) else (b, a) for a, b in pairs if a and b]
        lo = 1
        hi = max(a[-1] * b[-1] for a, b in pairs)
        while lo < hi:
            mid = (lo + hi) // 2
            count = 0
            for a, b in pairs:
                j = len(b)
                for x in a:
                    while j and b[j - 1] * x > mid:
                        j -= 1
                    if not j:
                        break
                    count += j
                if count >= k:
                    break
            if count >= k:
                hi = mid
            else:
                lo = mid + 1
        return sign * lo
```

时间为 O((m+n) log(U+1))，U 为最大乘积绝对值，辅助空间为 O(m+n)。

## 边界与验证

两个零相乘不能重复统计。负数绝对值越大排名越靠前，同积的不同下标必须保留。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 二分查找

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
