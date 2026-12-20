# 730. 统计不同回文子序列

[力扣中国站原题](https://leetcode.cn/problems/count-different-palindromic-subsequences/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0701-0800.md)

[本题判题记录](https://leetcode.cn/problems/count-different-palindromic-subsequences/submissions/764155568/)已核对 367/367 个用例。运行时间 266 ms，击败 **98.21%**，内存 19.2 MB，击败 98.21%。 [查看同语言对比](../../官方判题.md)

统计字符串中内容不同的非空回文子序列数量。

## 按回文两端字符分类并滚动区间

右端增加字符 c 时，只有首尾为 c 的那一类数量会改变。从右向左扫描起点，维护这一类的新数量，减去原分类值再加入新值。

## 为什么成立

当前区间若仅有末尾一个 c，只能构成单字符回文。否则用区间最左和最右的 c 作边界，能包住该类所有可能的内部回文。除去单独的 c 和一对 c，其他回文都与内部区间的非空回文一一对应。

## Python 3 实现

```python
class Solution:
    def countPalindromicSubsequences(self, s):
        mod = 10**9 + 7
        n = len(s)
        total = [0] * n
        by_char = {c: [0] * n for c in set(s)}
        for j, c in enumerate(s):
            row = by_char[c]
            diagonal = 0
            count = 1
            for i in range(j, -1, -1):
                if s[i] == c and i < j:
                    count = 2 + diagonal
                previous = total[i]
                total[i] = (previous - row[i] + count) % mod
                row[i] = count
                diagonal = previous
        return total[0]
```

时间为 O(n²)，辅助空间为 O(σn)，题中 σ 最多为四。

## 边界与验证

更新总数前保存旧值，下一起点需要这个旧值作为内层区间答案。按外层字符分组后，各组没有重复内容。

本地通过 2 组公开输入和 45 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

字符串 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
