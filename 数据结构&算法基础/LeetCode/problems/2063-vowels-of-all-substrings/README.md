# 2063. 所有子字符串中的元音

[力扣中国站原题](https://leetcode.cn/problems/vowels-of-all-substrings/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2001-2100.md)

求所有非空连续子串中元音出现次数的总和。

## 按元音所在位置计算覆盖它的子串数

每遇到一个元音，就把可选左端点数与可选右端点数相乘，累加到结果中。

## 为什么成立

位置 i 被某个子串包含，恰好要求左端点在零到 i，右端点在 i 到 n−1。两种选择互相独立，贡献是 (i+1)(n−i)。

## Python 3 实现

```python
class Solution:
    def countVowels(self, word):
        n = len(word)
        return sum((i + 1) * (n - i) for i, c in enumerate(word) if c in "aeiou")
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

同一个子串含多个元音时要分别贡献。全为辅音时结果为零。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数学 · 字符串 · 动态规划 · 组合数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
