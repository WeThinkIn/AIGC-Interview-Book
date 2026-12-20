# 392. 判断子序列

[力扣中国站原题](https://leetcode.cn/problems/is-subsequence/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0301-0400.md)

[本题判题记录](https://leetcode.cn/problems/is-subsequence/submissions/764047331/)已核对 23/23 个用例。运行时间 0 ms，击败 **100.00%**，内存 19 MB，击败 85.74%。 [查看同语言对比](../../官方判题.md)

判断能否从长串删除若干字符而保序得到目标串。

## 让匹配共享一个单向迭代器

为长串创建一个迭代器，逐个查找目标字符。每次匹配都会消耗直到该字符为止的输入，下次从其后继续。

## 为什么成立

把每个目标字符放到当前可用的最早位置，给余下字符保留的后缀最长。任意可行匹配都可逐步前移至这个选择。

## Python 3 实现

```python
class Solution:
    def isSubsequence(self, s, t):
        it = iter(t)
        return all(c in it for c in s)
```

时间为 O(m+n)，辅助空间为 O(1)。

## 边界与验证

全部查询必须共享同一个迭代器。目标串为空时自然返回真。

本地通过 2 组公开输入和 75 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

双指针 · 字符串 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
