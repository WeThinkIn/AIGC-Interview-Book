# 1032. 字符流

[力扣中国站原题](https://leetcode.cn/problems/stream-of-characters/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1001-1100.md)

每次读入一个小写字母，判断字符流是否以词表中某个词结尾。

## 倒序前缀树匹配字符流的后缀

将每个词倒序插入前缀树，用有长度上限的双端队列保存最近 L 个字母。查询时从最新字符向前逐步沿树行走。

## 为什么成立

词表中的一个词是当前后缀，等价于其逆序形式是倒读字符流的前缀。遇到任一词尾即可确定存在。

## Python 3 实现

```python
from collections import deque


class StreamChecker:
    def __init__(self, words):
        self.trie = {}
        self.buf = deque(maxlen=max(map(len, words)))
        for w in words:
            p = self.trie
            for c in reversed(w):
                p = p.setdefault(c, {})
            p[None] = True

    def query(self, letter):
        self.buf.append(letter)
        p = self.trie
        for c in reversed(self.buf):
            p = p.get(c)
            if p is None:
                return False
            if None in p:
                return True
        return False
```

时间为 构造 O(S)，查询 O(L)，辅助空间为 O(S+L)。

## 边界与验证

S 为词表总长度，L 为最长词长。查询成功后依然要保留字符流，供后续重叠匹配使用。

本地通过 1 组公开输入和 72 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

设计 · 字典树 · 数组 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
