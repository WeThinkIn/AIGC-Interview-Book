# LCR 062. 实现 Trie (前缀树)

[力扣中国站原题](https://leetcode.cn/problems/QC3q1f/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

实现单词插入、完整单词查找和前缀查找。

## 在前缀树路径末尾单独标记完整单词

用嵌套字典表示字符边。插入时只创建缺失的边，到单词末尾写入专用的 None 标记。两种查询共用遍历函数，完整单词查找还需检查结束标记。

## 为什么成立

同一前缀在树中只有一条路径。路径存在就能证明有已插入单词以该前缀开始，结束标记则额外证明路径本身就是完整单词。L 为本次查询长度，P 为不同前缀数。

## Python 3 实现

```python
class Trie:
    def __init__(self):
        self.root = {}

    def insert(self, word: str) -> None:
        node = self.root
        for c in word:
            if c not in node:
                node[c] = {}
            node = node[c]
        node[None] = True

    def _walk(self, prefix):
        node = self.root
        for c in prefix:
            if c not in node:
                return None
            node = node[c]
        return node

    def search(self, word: str) -> bool:
        node = self._walk(word)
        return node is not None and None in node

    def startsWith(self, prefix: str) -> bool:
        return self._walk(prefix) is not None
```

时间为 每次期望 O(L)，辅助空间为 O(P) 持久空间。

## 边界与验证

插入 apple 后，app 是有效前缀，但要再插入 app 才应判定它是一个完整单词。查询失败时不应创建新路径。

本地通过 1 组公开输入和 45 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

设计 · 字典树 · 哈希表 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
