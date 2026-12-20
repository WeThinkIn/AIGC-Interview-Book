# 720. 词典中最长的单词

[力扣中国站原题](https://leetcode.cn/problems/longest-word-in-dictionary/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0701-0800.md)

[本题判题记录](https://leetcode.cn/problems/longest-word-in-dictionary/submissions/764155030/)已核对 59/59 个用例。运行时间 8 ms，击败 **84.85%**，内存 19.1 MB，击败 96.97%。 [查看同语言对比](../../官方判题.md)

找能从一个字母开始每次加一个字母且每步都在字典中的最长单词。

## 按字典序从可构造前缀扩展

按字典序处理所有词，把空串当成可以出发的起点。当前词去掉最后一个字符后已可构造，就把它加入集合。

## 为什么成立

一个词的所有真前缀在字典序中都排在它之前。只需检查最长真前缀的可构造性，因为更短的前缀都已经被递推验证。

## Python 3 实现

```python
class Solution:
    def longestWord(self, words):
        known = {""}
        best = ""
        for word in sorted(words):
            if word[:-1] in known:
                known.add(word)
                if len(word) > len(best):
                    best = word
        return best
```

时间为 O(nL log(n+1))，L 为最大词长，辅助空间为 O(n+L)。

## 边界与验证

同长度保留首次遇到的词，自然满足字典序最小的要求。没有单字符起点时返回空串。

本地通过 2 组公开输入和 45 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

字典树 · 数组 · 哈希表 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
