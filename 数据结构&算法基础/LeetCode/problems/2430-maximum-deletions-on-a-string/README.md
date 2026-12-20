# 2430. 对字母串可执行的最大删除数

[力扣中国站原题](https://leetcode.cn/problems/maximum-deletions-on-a-string/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2401-2500.md)

每步可删除整个剩余字符串，或者在开头两段相同的情况下只删第一段，求最大删除次数。

## 滚动维护相邻重复前缀的匹配长度

从右到左求每个后缀能执行的最多操作数。枚举第二段起点 j，复用下一行 j+1 处的公共前缀长度，若至少达到两起点之差就能删掉第一段并接上 j 的最优结果。

## 为什么成立

每种可选第一步都对应一个满足重复条件的第二段起点，或直接结束。公共前缀长度在两字符相同时等于两个起点都后移一位的结果加一，不同时为零。按 j 递增扫描，从而读取 j+1 时仍是上一行的状态。

## Python 3 实现

```python
class Solution:
    def deleteString(self, s):
        n = len(s)
        if s.count(s[0]) == n:
            return n
        dp = [1] * n
        lcp = [0] * (n + 1)
        for i in range(n - 2, -1, -1):
            best = 1
            for j in range(i + 1, n):
                if s[i] == s[j]:
                    length = lcp[j + 1] + 1
                    lcp[j] = length
                    if length >= j - i and dp[j] + 1 > best:
                        best = dp[j] + 1
                else:
                    lcp[j] = 0
            dp[i] = best
        return dp[0]
```

时间为 O(n²)，辅助空间为 O(n)。

## 边界与验证

即使两段放不下，也要更新相应的前缀匹配长度，供下一行复用。所有字母相同时可以每次删除一个，直接返回串长。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字符串 · 动态规划 · 字符串匹配 · 哈希函数

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
