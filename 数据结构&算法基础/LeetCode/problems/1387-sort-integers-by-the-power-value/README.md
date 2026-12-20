# 1387. 将整数按权重排序

[力扣中国站原题](https://leetcode.cn/problems/sort-integers-by-the-power-value/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1301-1400.md)

按整数依照奇偶规则变成一所需的步数排序，同步数时取较小者在前，返回第 k 项。

## 缓存轨迹后缀并稳定排序

逐个模拟直到遇到已知步数的值，再逆序为路径中所有值填入步数。对升序区间按步数稳定排序。

## 为什么成立

每个正整数的下一步唯一确定，走到相同整数后的轨迹完全一致。逆向每退一步增加一次计数，因此缓存和完整模拟相同。

## Python 3 实现

```python
class Solution:
    def getKth(self, lo, hi, k):
        memo = {1: 0}

        def power(v):
            x = v
            path = []
            while x not in memo:
                path.append(x)
                x = x // 2 if x % 2 == 0 else 3 * x + 1
            p = memo[x]
            for y in reversed(path):
                p += 1
                memo[y] = p
            return memo[v]

        return sorted(range(lo, hi + 1), key=power)[k - 1]
```

时间为 O(U+m log m) 期望，m 为区间长度，U 为访问过的不同整数数，辅助空间为 O(U+m)。

## 边界与验证

一的权重为零。中途可能超过上界，缓存必须允许区间之外的键。

本地通过 2 组公开输入和 84 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

记忆化 · 动态规划 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
