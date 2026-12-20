# 2309. 兼具大小写的最好英文字母

[力扣中国站原题](https://leetcode.cn/problems/greatest-english-letter-in-upper-and-lower-case/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2301-2400.md)

在一个只含英文字母的字符串中找出大小写均出现、字母序最大的字母，并返回其大写形式。

## 按逆字母序寻找同时出现的大小写形式

把全部字符放入集合。从 Z 开始逆序检查，每次判断大写形式和小写形式是否都在集合中。

## 为什么成立

字符是否出现只依赖集合成员关系。候选按字母序递减，第一次满足两个存在性条件的字母就是最优结果。

## Python 3 实现

```python
from string import ascii_uppercase


class Solution:
    def greatestLetter(self, s):
        present = set(s)
        for ch in reversed(ascii_uppercase):
            if ch in present and ch.lower() in present:
                return ch
        return ""
```

时间为 O(n)，辅助空间为 O(1) 固定英文字母表。

## 边界与验证

不能在建集合前统一大小写，否则会丢掉是否两种形式都存在的信息。

本地通过 3 组公开输入和 65 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

哈希表 · 字符串 · 枚举

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
