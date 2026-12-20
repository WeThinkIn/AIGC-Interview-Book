# 648. 单词替换

[力扣中国站原题](https://leetcode.cn/problems/replace-words/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0601-0700.md)

[本题判题记录](https://leetcode.cn/problems/replace-words/submissions/764150991/)已核对 130/130 个用例。运行时间 30 ms，击败 **88.76%**，内存 30.9 MB，击败 37.08%。 [查看同语言对比](../../官方判题.md)

用字典中最短的匹配前缀替换句子里的每个词。

## 沿前缀树找到最短词根

构造词根前缀树，终止节点保存原词根。沿句子中的单词逐字查询，遇到第一个终止节点立即返回它。

## 为什么成立

查询经过的所有节点对应当前单词的前缀，越早到达的终止节点对应越短的合法词根。

## Python 3 实现

```python
class Solution:
    def replaceWords(self, dictionary, sentence):
        trie = {}
        for base in dictionary:
            node = trie
            for c in base:
                if "" in node:
                    break
                node = node.setdefault(c, {})
            else:
                node[""] = base

        def replace(word):
            node = trie
            for c in word:
                if c not in node:
                    break
                node = node[c]
                if "" in node:
                    return node[""]
            return word

        return " ".join(map(replace, sentence.split()))
```

时间为 期望 O(D+S)，辅助空间为 O(D+S)。

## 边界与验证

字典里若已有更短的词根，继续插入更长的同前缀词不会改变查询结果。D 和 S 分别为字典与句子的总字符数。

本地通过 2 组公开输入和 90 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

字典树 · 数组 · 哈希表 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
