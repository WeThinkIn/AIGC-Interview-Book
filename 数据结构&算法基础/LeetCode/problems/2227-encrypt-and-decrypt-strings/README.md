# 2227. 加密解密字符串

[力扣中国站原题](https://leetcode.cn/problems/encrypt-and-decrypt-strings/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2201-2300.md)

字符经过固定映射后形成双字符编码，支持将单词编码，并统计给定编码可以由多少个字典词生成。

## 预先统计每种编码对应多少个字典词

先建立从字母到双字符的映射表。把每个可完整编码的字典词转换一次，用计数表保存对应编码的出现次数。查询时直接返回计数。

## 为什么成立

虽然一个编码片段可能对应多个原字母，但合法的原词必须存在于给定字典中。从词到编码的结果唯一，逐个统计全部字典词就不会重复或漏掉合法原词。L 为字典总长度，w 为查询长度。

## Python 3 实现

```python
from collections import Counter


class Encrypter:
    def __init__(self, keys, values, dictionary):
        self.table = dict(zip(keys, values))
        self.freq = Counter()
        for word in dictionary:
            code = self.encrypt(word)
            if code:
                self.freq[code] += 1

    def encrypt(self, word1):
        try:
            return "".join(map(self.table.__getitem__, word1))
        except KeyError:
            return ""

    def decrypt(self, word2):
        return self.freq[word2]
```

时间为 预处理 O(L)，查询期望 O(w) 含字符串哈希，辅助空间为 O(L)。

## 边界与验证

遇到没有映射的字母，整个词应返回空字符串。不能直接跳过这种字母，否则会误计不存在的对应关系。

本地通过 1 组公开输入和 65 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

设计 · 字典树 · 数组 · 哈希表

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
