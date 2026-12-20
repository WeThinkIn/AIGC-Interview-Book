# 804. 唯一摩尔斯密码词

[力扣中国站原题](https://leetcode.cn/problems/unique-morse-code-words/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0801-0900.md)

按给定的点划编码替换单词里的每个字母，求不同编码结果的个数。

## 按固定替换表编码后去重

按字母顺序建立字符替换表。每个单词整串转换后，以转换结果作为集合元素。

## 为什么成立

替换表逐字符拼接编码，得到的串和题设编码一一对应。集合按完整编码判断相等，因此即使不同单词得到同一编码也只计一次。

## Python 3 实现

```python
class Solution:
    def uniqueMorseRepresentations(self, words):
        codes = ".- -... -.-. -.. . ..-. --. .... .. .--- -.- .-.. -- -. --- .--. --.- .-. ... - ..- ...- .-- -..- -.-- --..".split()
        table = str.maketrans({chr(i + 97): v for i, v in enumerate(codes)})
        return len({w.translate(table) for w in words})
```

时间为 O(L) 期望，L 为总字符数，辅助空间为 O(L)。

## 边界与验证

字母之间没有分隔符，不能用字母编码组成的元组代替拼接串。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
