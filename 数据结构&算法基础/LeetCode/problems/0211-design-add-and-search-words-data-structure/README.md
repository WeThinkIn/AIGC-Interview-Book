# 211. 添加与搜索单词 - 数据结构设计

[力扣中国站原题](https://leetcode.cn/problems/design-add-and-search-words-data-structure/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0201-0300.md)

[本题判题记录](https://leetcode.cn/problems/design-add-and-search-words-data-structure/submissions/764042289/)已核对 31/31 个用例。运行时间 1077 ms，击败 **76.61%**，内存 54.6 MB，击败 87.03%。 [查看同语言对比](../../官方判题.md)

设计可增添单词的字典，查询时点号可匹配任意一个字母。

## 前缀树只在通配符处分支

各单词共享前缀路径，以独立的结束标记保存完整单词。查询普通字母时只沿对应的边走，点号处枚举所有字母边。

## 为什么成立

进入深度 i 的节点时，已走过的字母恰好匹配查询词前 i 位。枚举所有合法后继并在末尾检查结束标记，正好判断是否存在完整匹配。

## Python 3 实现

```python
class WordDictionary:
    def __init__(self):
        self.root = {}

    def addWord(self, word):
        p = self.root
        for ch in word:
            if ch not in p:
                p[ch] = {}
            p = p[ch]
        p[None] = True

    def search(self, word):
        def match(p, i):
            while i < len(word):
                c = word[i]
                if c == ".":
                    return any(
                        match(child, i + 1)
                        for key, child in p.items()
                        if key is not None
                    )
                p = p.get(c)
                if p is None:
                    return False
                i += 1
            return None in p

        return match(self.root, 0)
```

时间为 插入 O(L)，查询 O(V)，V 为实际访问节点数，辅助空间为 存储 O(S)，S 为总字符数，单次查询栈 O(L)。

## 边界与验证

结束标记不能当成通配符的候选。较长单词的前缀未必已被单独加入。

本地通过 1 组公开输入和 100 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

深度优先搜索 · 设计 · 字典树 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
