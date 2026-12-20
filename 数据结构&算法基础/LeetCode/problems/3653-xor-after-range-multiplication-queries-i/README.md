# 3653. 区间乘法查询后的异或 I

[力扣中国站原题](https://leetcode.cn/problems/xor-after-range-multiplication-queries-i/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/3601-3700.md)

依次对指定范围内等间距的元素做模乘更新，返回最后全部元素的异或。

## 按步长只更新实际命中的下标

每组查询用带步长的 range 从左端开始，直到超过右端，原地乘上给定值并取模。最后只做一次全数组异或。

## 为什么成立

带步长遍历恰好覆盖需要修改的全部下标，每次立即取模不会影响后续模乘。全部查询完成后逐项异或得到目标结果。

## Python 3 实现

```python
from functools import reduce
from operator import xor


class Solution:
    def xorAfterQueries(self, nums, queries):
        mod = 1_000_000_007
        for l, r, k, v in queries:
            for i in range(l, r + 1, k):
                nums[i] = nums[i] * v % mod
        return reduce(xor, nums)
```

时间为 O(n+∑(1+⌊(r−l)/k⌋))，辅助空间为 O(1)。

## 边界与验证

本题第一版的数组长度和查询数均不超过一千，直接更新最多一百万次。区间右端若恰好命中也要更新。

本地通过 2 组公开输入和 85 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 分治 · 前缀和 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
