# 189. 轮转数组

[中国站原题](https://leetcode.cn/problems/rotate-array/) · 普通数组 · 中等 · [Python 3 源码](solution.py) · [题单](../../README.md)

[本题判题记录](https://leetcode.cn/problems/rotate-array/submissions/764027491/)已核对 695/695 个用例。运行时间 106 ms，击败 **67.66%**，内存 34.9 MB，击败 16.53%。 [查看同语言对比](../../官方判题.md)

把数组原地向右轮转 k 位，允许 k 大于数组长度。

## 沿下标置换的环搬运元素

将 k 对 n 取模。原位置 i 的元素应移动到 (i+k) mod n。用一个变量携带即将写入的值，同时取走被覆盖的旧值，直到回到起点。

## 为什么成立

返回起点的最小正步数为 n/gcd(n,k)。因此共有 gcd(n,k) 个互不相交的环，用连续的这些起点恰好覆盖全部下标。

## Python 3

```python
from math import gcd


class Solution:
    def rotate(self, nums: list[int], k: int) -> None:
        n = len(nums)
        k %= n
        if not k:
            return
        for start in range(gcd(k, n)):
            i, carry = start, nums[start]
            while True:
                i = (i + k) % n
                nums[i], carry = carry, nums[i]
                if i == start:
                    break
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

n=6、k=2 时有两个环。只从下标 0 出发会遗漏全部奇数位置。k 是 n 的倍数时无需搬运。

本地已核对 2 组公开输入和 45 组补充用例。已核对力扣中国站的判题结果。 [核对记录](verification.json)

[上一题 · 合并区间](../0056-merge-intervals/README.md) · [下一题 · 除了自身以外数组的乘积](../0238-product-of-array-except-self/README.md)
