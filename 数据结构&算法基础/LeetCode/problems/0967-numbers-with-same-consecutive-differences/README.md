# 967. 连续差相同的数字

[力扣中国站原题](https://leetcode.cn/problems/numbers-with-same-consecutive-differences/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0901-1000.md)

列出所有恰好 n 位、相邻数字之差的绝对值都为 k 的正整数。

## 根据末位数字直接扩展合法前缀

第一位只能取一到九，之后根据当前末位向下减 k 或向上加 k。只把仍在零到九之间的数字接到末尾。

## 为什么成立

每一个合法数的前缀都满足相邻差条件。由最后一个数字出发，枚举的两种可能覆盖且只覆盖所有合法后继。

## Python 3 实现

```python
class Solution:
    def numsSameConsecDiff(self, n, k):
        out = list(range(1, 10))
        for _ in range(n - 1):
            nxt = []
            for x in out:
                last = x % 10
                if last >= k:
                    nxt.append(10 * x + last - k)
                if k and last + k <= 9:
                    nxt.append(10 * x + last + k)
            out = nxt
        return out
```

时间为 O(2ⁿ) 上界，k=0 时 O(n)，辅助空间为 O(2ⁿ) 上界。

## 边界与验证

当 k 等于零时，加减得到的是同一个数字，只保留一次。后续数字允许为零。

本地通过 2 组公开输入和 42 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

广度优先搜索 · 回溯

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
