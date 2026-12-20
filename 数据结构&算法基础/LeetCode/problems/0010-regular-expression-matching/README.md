# 10. 正则表达式匹配

[力扣中国站原题](https://leetcode.cn/problems/regular-expression-matching/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0001-0100.md)

[本题判题记录](https://leetcode.cn/problems/regular-expression-matching/submissions/764033176/)已核对 354/354 个用例。运行时间 4 ms，击败 **86.31%**，内存 19.3 MB，击败 37.17%。 [查看同语言对比](../../官方判题.md)

用普通字符、点号和星号组成的模式匹配整段文本。星号允许前一项重复任意次。

## 把星号并到它前面的模式单元

先把 a* 一类组合视作一个单元。滚动数组由左向右更新。普通单元消耗一个字符并向前退一个单元，带星单元可以直接跳过，也可以匹配当前字符后继续保留。

## 为什么成立

设文本长 m、模式长 n。星号对应的零次和至少一次两种选择覆盖所有匹配方式。当前行左邻、上一行同列和上一行左邻分别对应这三种转移。

## Python 3 实现

```python
class Solution:
    def isMatch(self, s: str, p: str) -> bool:
        # 第 j 位为真表示当前文本前缀能被前 j 个模式单元完整匹配。
        units = []
        for symbol in p:
            if symbol == "*":
                units[-1] = (units[-1][0], True)
            else:
                units.append((symbol, False))
        dp = [True] + [False] * len(units)
        for j, (_, repeat) in enumerate(units, 1):
            dp[j] = repeat and dp[j - 1]
        for ch in s:
            diagonal, dp[0] = dp[0], False
            for j, (pattern, repeat) in enumerate(units, 1):
                old = dp[j]
                match = pattern == "." or pattern == ch
                dp[j] = (
                    (dp[j - 1] or (match and old)) if repeat else (match and diagonal)
                )
                diagonal = old
        return dp[-1]
```

时间为 O(mn)，辅助空间为 O(n)。

## 边界与验证

空文本只能匹配完全由可跳过单元组成的模式。点号只匹配一个字符，a* 也可以一个 a 都不匹配。

本地通过 3 组公开输入和 100 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

递归 · 字符串 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
