# 1898. 可移除字符的最大数目

[力扣中国站原题](https://leetcode.cn/problems/maximum-number-of-removable-characters/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1801-1900.md)

按给定次序删除字符，求仍能使 p 成为剩余字符串子序列的最大删除数量。

## 记录删除次序并二分能保留子序列的最晚时刻

为原串每个位置标记被删轮次。检查第 k 轮时跳过已删除的位置，从左到右尽早匹配模式串各字符，并二分最后可行的 k。

## 为什么成立

每次匹配尽可能早的位置会为后续字符保留最大的可用范围，因此贪心检查准确。继续删除不会创造新子序列，可行时刻必定构成一个前缀。

## Python 3 实现

```python
class Solution:
    def maximumRemovals(self, s, p, removable):
        n = len(removable)
        when = [n + 1] * len(s)
        for i, p0 in enumerate(removable, 1):
            when[p0] = i

        def ok(k):
            j = 0
            for i, c in enumerate(s):
                if when[i] > k and c == p[j]:
                    j += 1
                    if j == len(p):
                        return True
            return False

        lo, hi = 0, n
        while lo < hi:
            k = (lo + hi + 1) // 2
            if ok(k):
                lo = k
            else:
                hi = k - 1
        return lo
```

时间为 O(n log(r+2))，r 为可删除下标数，辅助空间为 O(n)。

## 边界与验证

未列入删除表的位置标为全部操作之后。删除表为空时直接返回零。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 双指针 · 字符串 · 二分查找

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
