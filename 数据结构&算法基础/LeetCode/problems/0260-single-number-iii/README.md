# 260. 只出现一次的数字 III

[力扣中国站原题](https://leetcode.cn/problems/single-number-iii/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0201-0300.md)

[本题判题记录](https://leetcode.cn/problems/single-number-iii/submissions/764043288/)已核对 35/35 个用例。运行时间 2 ms，击败 **80.99%**，内存 20.6 MB，击败 60.00%。 [查看同语言对比](../../官方判题.md)

数组中有两个只出现一次的整数，其他数各出现两次，求这两个整数。

## 用异或结果中的最低置位分组

全体异或得到两个单独值的异或。提取其中最低的一位 1，重新遍历时只异或该位为 1 的组，另一个值由总异或还原。

## 为什么成立

相同值的两次出现进入同一组并相互抵消。目标值在所选位上一定不同，因此每组恰好剩一个单独值。

## Python 3 实现

```python
from operator import xor
from functools import reduce


class Solution:
    def singleNumber(self, nums):
        diff = reduce(xor, nums)
        mask = diff & -diff
        one = 0
        for x in nums:
            if x & mask:
                one ^= x
        return [one, one ^ diff]
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

题设保证两个值不同，所以分组位存在。Python 的按位运算同样适用于负数。

本地通过 3 组公开输入和 101 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

位运算 · 数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
