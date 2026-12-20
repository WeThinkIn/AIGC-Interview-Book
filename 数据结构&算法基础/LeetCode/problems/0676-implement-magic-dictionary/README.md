# 676. 实现一个魔法字典

[力扣中国站原题](https://leetcode.cn/problems/implement-magic-dictionary/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0601-0700.md)

[本题判题记录](https://leetcode.cn/problems/implement-magic-dictionary/submissions/764152620/)已核对 83/83 个用例。运行时间 132 ms，击败 **27.78%**，内存 21.2 MB，击败 42.59%。 [查看同语言对比](../../官方判题.md)

判断查询词能否恰好替换一个字母后出现在字典里。

## 掩去一个位置并记录这个位置见过的字母

对每个单词轮流将一个位置改为通配符，记录该模式对应位置出现过哪些字母。查询时重复产生各个模式。

## 为什么成立

两个词同一位置以外完全相同，才会有相同的模式。只要模式中含有与查询字母不同的字母，就能完成恰好一次替换。

## Python 3 实现

```python
class MagicDictionary:
    def __init__(self):
        self.patterns = {}

    def buildDict(self, dictionary):
        table = {}
        for word in dictionary:
            for i, c in enumerate(word):
                mark = word[:i] + "*" + word[i + 1 :]
                table[mark] = table.get(mark, 0) | (1 << (ord(c) - 97))
        self.patterns = table

    def search(self, searchWord):
        for i, c in enumerate(searchWord):
            mask = self.patterns.get(searchWord[:i] + "*" + searchWord[i + 1 :], 0)
            if mask and mask != 1 << (ord(c) - 97):
                return True
        return False
```

时间为 构建 O(∑Lᵢ²)，查询 O(L²)，辅助空间为 O(∑Lᵢ²)。

## 边界与验证

查询词原本在字典里也可能有另一个合法答案。Python 的切片会复制字符，复杂度需要计入构造模式的时间。

本地通过 1 组公开输入和 90 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

深度优先搜索 · 设计 · 字典树 · 哈希表

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
