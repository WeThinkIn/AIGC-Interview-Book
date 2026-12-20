# 1639. 通过给定词典构造目标字符串的方案数

[力扣中国站原题](https://leetcode.cn/problems/number-of-ways-to-form-a-target-string-given-a-dictionary/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1601-1700.md)

依次从严格递增的列号中任选单词取字符，求构成目标串的方案数。

## 按列统计字符频次并逆序更新目标前缀

扫描单词矩阵各列，统计这一列每个字符出现的次数。对所有可完成的目标前缀逆序更新，保留跳过本列与用本列追加一个字符两种方案。

## 为什么成立

选用本列时，对应字符有多少个来源就有多少种不同选择。前缀长度倒序更新保证本列只用一次。若剩余列连最短需要的字符也补不齐，该状态可跳过。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def numWays(self, words, target):
        m = len(target)
        n = len(words[0])
        if m > n:
            return 0
        mod = 1000000007
        dp = [1] + [0] * m
        for i, column in enumerate(zip(*words)):
            freq = Counter(column)
            for j in range(min(i, m - 1), max(-1, m - n + i - 1), -1):
                dp[j + 1] = (dp[j + 1] + dp[j] * freq[target[j]]) % mod
        return dp[m]
```

时间为 O(L(W+T))，L 为词长，W 为词数，T 为目标长度，辅助空间为 O(W+T)。

## 边界与验证

空前缀初始有一种构造。相同单词出现在不同位置也代表独立选择。

本地通过 2 组公开输入和 66 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 字符串 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
