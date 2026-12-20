# 639. 解码方法 II

[力扣中国站原题](https://leetcode.cn/problems/decode-ways-ii/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0601-0700.md)

[本题判题记录](https://leetcode.cn/problems/decode-ways-ii/submissions/764150524/)已核对 218/218 个用例。运行时间 145 ms，击败 **97.26%**，内存 19.5 MB，击败 98.63%。 [查看同语言对比](../../官方判题.md)

统计含星号的数字串在一到二十六映射下有多少种解码方法。

## 按结尾长度统计通配符的合法取值

单字符的贡献乘以前一个前缀方案数，双字符的贡献乘以再前一个前缀方案数。只保留这两个计数和上一个字符。

## 为什么成立

每种解码最后一组必为一位或两位。相邻两个星号能组成 11 到 19 和 21 到 26 共十五个两位数，其余情形根据已知十位或个位确定可选数量。

## Python 3 实现

```python
class Solution:
    def numDecodings(self, s):
        mod = 10**9 + 7
        older, ways = 0, 1
        prev = ""
        for c in s:
            a = 9 if c == "*" else int(c != "0")
            if prev == "*":
                b = 15 if c == "*" else 2 if c <= "6" else 1
            elif prev == "1":
                b = 9 if c == "*" else 1
            elif prev == "2":
                b = 6 if c == "*" else int(c <= "6")
            else:
                b = 0
            older, ways = ways, (ways * a + older * b) % mod
            prev = c
        return ways
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

星号不能变成零，已知零却能与前面的 1 或 2 配对。每轮都对 1,000,000,007 取模。

本地通过 3 组公开输入和 52 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

字符串 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
