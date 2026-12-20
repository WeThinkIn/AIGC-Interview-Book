# 1935. 可以输入的最大单词数

[力扣中国站原题](https://leetcode.cn/problems/maximum-number-of-words-you-can-type/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1901-2000.md)

给定键盘上损坏的字母，求文本里仍能完整输入的单词数。

## 按单词检查是否与损坏字母集合相交

将损坏字母放入集合。按空格拆分文本，对每个单词检查其中是否完全没有损坏字母。

## 为什么成立

能输入一个完整单词要求其中每个字符都可用，这恰好等价于与损坏字母集合不相交。逐词判断即可。

## Python 3 实现

```python
class Solution:
    def canBeTypedWords(self, text, brokenLetters):
        broken = set(brokenLetters)
        return sum(broken.isdisjoint(w) for w in text.split())
```

时间为 O(n)，辅助空间为 O(n)，含分词结果。

## 边界与验证

相同单词在不同位置重复出现时要分别计数。没有损坏字母时所有词都可输入。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

哈希表 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
