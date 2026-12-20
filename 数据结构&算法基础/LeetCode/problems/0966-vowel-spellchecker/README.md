# 966. 元音拼写检查器

[力扣中国站原题](https://leetcode.cn/problems/vowel-spellchecker/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0901-1000.md)

按精确匹配、忽略大小写、忽略元音差异的优先级纠正查询词。

## 按精确、忽略大小写、替换元音三级建表

保留原词集合，并建立全小写和小写后统一替换元音两种字典。每个键只记录词表中最早出现的原词。

## 为什么成立

元音被同一标记替换后，两个键相同当且仅当长度相同、辅音及其位置相同且元音位置相同。由严格到宽松逐级查表可落实优先级。

## Python 3 实现

```python
class Solution:
    def spellchecker(self, wordlist, queries):
        exact = set(wordlist)
        lower = {}
        vowels = {}
        table = str.maketrans("aeiou", "*****")
        for w in wordlist:
            key = w.lower()
            lower.setdefault(key, w)
            vowels.setdefault(key.translate(table), w)
        out = []
        for q in queries:
            if q in exact:
                out.append(q)
            else:
                key = q.lower()
                out.append(
                    lower[key] if key in lower else vowels.get(key.translate(table), "")
                )
        return out
```

时间为 期望 O(S)，辅助空间为 O(W)。

## 边界与验证

S 为全部输入字符数，W 为词表字符数。精确命中直接返回查询词，全部失配返回空串。

本地通过 2 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
