# 686. 重复叠加字符串匹配

[力扣中国站原题](https://leetcode.cn/problems/repeated-string-match/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0601-0700.md)

[本题判题记录](https://leetcode.cn/problems/repeated-string-match/submissions/764153182/)已核对 64/64 个用例。运行时间 0 ms，击败 **100.00%**，内存 18.9 MB，击败 99.11%。 [查看同语言对比](../../官方判题.md)

求最少重复多少次 a 才能让 b 成为其中的连续子串。

## 只检查长度下界和多一轮的拼接

先把 a 重复到首次不短于 b，检查是否已经包含。否则再补一个完整的 a，以容纳从中途开始的匹配。

## 为什么成立

任何匹配都能把起点按周期向前平移到第一个 a 内。起点偏移最多为 a 的长度减一，所以比长度下界多拼一次一定足够。

## Python 3 实现

```python
class Solution:
    def repeatedStringMatch(self, a, b):
        k = (len(b) + len(a) - 1) // len(a)
        text = a * k
        if b in text:
            return k
        return k + 1 if b in text + a else -1
```

时间为 O(m+n) 个字符的构造与搜索，按 CPython 长串匹配，辅助空间为 O(m+n)。

## 边界与验证

必须匹配连续子串。两次检查都失败时，无论再拼多少次都不会出现新起点。

本地通过 2 组公开输入和 52 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

字符串 · 字符串匹配 · KMP 算法 · Boyer–Moore 算法

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
