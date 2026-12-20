# 4141. 质数差的最长子序列 II

[力扣中国站原题](https://leetcode.cn/problems/longest-subsequence-with-prime-differences-ii/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/4101-4200.md)

要求相邻的两个所选数值之差的绝对值为质数，求最长子序列。

## 用末尾数值合并等价状态

记 U 为最大值与最小值之差，d 为不同值个数。先用埃氏筛标记不超过 U 的质数。读到 x 时枚举已有末尾值 y，若 |x−y| 是质数，就能把以 y 结尾的最长序列接上 x。

## 为什么成立

末尾数值相同的两个序列对以后元素的可接性完全相同，只需保留较长的那个。按输入顺序更新即可保证下标递增。U 小于 2 时可以直接返回 1。

## Python 3 实现

```python
from math import isqrt


class Solution:
    def longestGoodSubsequence(self, nums: list[int]) -> int:
        upper = max(nums) - min(nums)
        if upper < 2:
            return 1
        prime = bytearray(b"\x01") * (upper + 1)
        prime[:2] = b"\x00\x00"
        for p in range(2, isqrt(upper) + 1):
            if prime[p]:
                prime[p * p :: p] = bytes((upper - p * p) // p + 1)

        # only the best subsequence per distinct ending value can improve an answer
        ends = {}
        for x in nums:
            best = ends.get(x, 1)
            for prev, size in ends.items():
                if size >= best and prime[abs(x - prev)]:
                    best = size + 1
            ends[x] = best
        return max(ends.values())
```

时间为 O(U log log U + nd)，U ≥ 3，辅助空间为 O(U + d)。

## 边界与验证

[5, 7, 5] 可以取满 3 项。先对原数组去重或排序都会丢失顺序信息。筛表大小依赖值域，大跨度时会额外占用内存。

本地通过 2 组公开输入和 212 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)



[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
