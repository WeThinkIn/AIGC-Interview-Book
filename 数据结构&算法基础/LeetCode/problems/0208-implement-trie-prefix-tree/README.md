# 208. 实现 Trie (前缀树)

[中国站原题](https://leetcode.cn/problems/implement-trie-prefix-tree/) · 图论 · 中等 · [Python 3 源码](solution.py) · [题单](../../README.md)

[本题判题记录](https://leetcode.cn/problems/implement-trie-prefix-tree/submissions/764029129/)已核对 17/17 个用例。运行时间 27 ms，击败 **97.81%**，内存 31.1 MB，击败 92.86%。 [查看同语言对比](../../官方判题.md)

实现单词插入、完整单词查找和前缀查找。

## 在前缀树路径末尾单独标记完整单词

用嵌套字典表示字符边。插入时只创建缺失的边，到单词末尾写入专用的 None 标记。两种查询共用遍历函数，完整单词查找还需检查结束标记。

## 为什么成立

同一前缀在树中只有一条路径。路径存在就能证明有已插入单词以该前缀开始，结束标记则额外证明路径本身就是完整单词。L 为本次查询长度，P 为不同前缀数。

## Python 3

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

本地已核对 1 组公开输入和 45 组补充用例。已核对力扣中国站的判题结果。 [核对记录](verification.json)

[上一题 · 课程表](../0207-course-schedule/README.md) · [下一题 · 全排列](../0046-permutations/README.md)
