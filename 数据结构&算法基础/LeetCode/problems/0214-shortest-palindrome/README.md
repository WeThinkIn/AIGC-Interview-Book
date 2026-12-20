# 214. 最短回文串

[力扣中国站原题](https://leetcode.cn/problems/shortest-palindrome/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0201-0300.md)

[本题判题记录](https://leetcode.cn/problems/shortest-palindrome/submissions/764042338/)已核对 128/128 个用例。运行时间 40 ms，击败 **86.78%**，内存 23.2 MB，击败 24.67%。 [查看同语言对比](../../官方判题.md)

只能在字符串前面添加字符，求能得到的最短回文串。

## 用前缀函数找最长回文前缀

把原串、分隔符和反串拼接起来，计算 KMP 前缀函数。末项给出最长回文前缀长度，把其余后缀翻转后补到最前面。

## 为什么成立

原串中能与反串后缀相等的前缀必然等于自身翻转。前补字符要与原串末尾逐个配对，所以剩下的前缀越长，需要补的字符就越少。

## Python 3 实现

```python
class Solution:
    def shortestPalindrome(self, s):
        rev = s[::-1]
        text = s + "#" + rev
        pi = [0] * len(text)
        j = 0
        for i in range(1, len(text)):
            while j and text[i] != text[j]:
                j = pi[j - 1]
            if text[i] == text[j]:
                j += 1
            pi[i] = j
        return rev[: len(s) - j] + s
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

分隔符须不在输入字母表内，防止匹配跨过边界。空串对应的匹配长度为零。

本地通过 2 组公开输入和 101 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

字符串 · 字符串匹配 · Manacher 算法 · 哈希函数

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
