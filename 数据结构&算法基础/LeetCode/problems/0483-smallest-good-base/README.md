# 483. 最小好进制

[力扣中国站原题](https://leetcode.cn/problems/smallest-good-base/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0401-0500.md)

[本题判题记录](https://leetcode.cn/problems/smallest-good-base/submissions/764051894/)已核对 109/109 个用例。运行时间 2 ms，击败 **97.73%**，内存 19.1 MB，击败 55.68%。 [查看同语言对比](../../官方判题.md)

给定十进制正整数字符串，找出使其各位均为一的最小进制。

## 从最长全一表示开始二分进制

从二进制允许的最大位数开始，逐次减小最高指数。固定指数后，对进制二分查找，用整数等比和精确判断是否等于目标。

## 为什么成立

等比和随进制和项数分别严格增加。同一目标若能用更多位的一表示，对应进制一定更小。因而降序枚举位数第一次成功时进制最小。

## Python 3 实现

```python
class Solution:
    def smallestGoodBase(self, n):
        target = int(n)
        for power in range(target.bit_length() - 1, 1, -1):
            lo = 2
            hi = 1 << ((target.bit_length() + power - 1) // power)
            while lo <= hi:
                base = (lo + hi) // 2
                value = (base ** (power + 1) - 1) // (base - 1)
                if value == target:
                    return str(base)
                if value < target:
                    lo = base + 1
                else:
                    hi = base - 1
        return str(target - 1)
```

时间为 O(log² N · log log N)，按整数幂快速计算的运算次数计，辅助空间为 O(log N) 位。

## 边界与验证

用位长给出根的整数上界，避免浮点取根遗漏候选。若三位及以上都无解，N−1 进制下的 11 总是可行。

本地通过 3 组公开输入和 65 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数学 · 二分查找

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
