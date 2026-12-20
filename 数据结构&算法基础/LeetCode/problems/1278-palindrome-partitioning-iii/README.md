# 1278. 分割回文串 III

[力扣中国站原题](https://leetcode.cn/problems/palindrome-partitioning-iii/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1201-1300.md)

把字符串划分成恰好 k 个非空回文串，求最少需要修改的字符数。

## 预处理回文化成本，再枚举最后一段

先统计每个区间的不同对称字符对数。再对段数逐层递推，枚举最后一段从哪个下标开始，累加前缀最优修改数和本段回文化成本。

## 为什么成立

一对不同的对称字符至少要改一个，且改一个就够。各对独立，段与段之间也互不影响，因此按最后一个分界求最小值即可。

## Python 3 实现

```python
class Solution:
    def palindromePartition(self, s, k):
        n = len(s)
        cost = [[0] * n for _ in range(n)]
        for i in range(n - 2, -1, -1):
            for j in range(i + 1, n):
                cost[i][j] = cost[i + 1][j - 1] + (s[i] != s[j])
        prev = [0] + cost[0][:]
        for p in range(2, k + 1):
            row = [n] * (n + 1)
            for j in range(p, n + 1):
                row[j] = min(prev[i] + cost[i][j - 1] for i in range(p - 1, j))
            prev = row
        return prev[n]
```

时间为 O(kn²)，辅助空间为 O(n²)。

## 边界与验证

两字符区间内部为空，对应成本为零。每段必须非空，枚举时为此前的各段预留至少一个字符。

本地通过 3 组公开输入和 68 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字符串 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
