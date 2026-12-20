# 2514. 统计同位异构字符串数目

[力扣中国站原题](https://leetcode.cn/problems/count-anagrams/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2501-2600.md)

每个单词可独立重排其内部字母，统计能形成的不同句子数量并取模。

## 逐字符累积多重排列的分子和分母

从左到右遍历各词，分子累乘当前字符在本词中的位置，分母累乘它在本词中已出现的次数。遇到空格重置局部计数，结尾只求一次模逆元。

## 为什么成立

一个有重复字符的单词的不同排列数为词长阶乘除以各字符次数阶乘之积。逐字符累乘正好形成这些阶乘，单词之间独立，所以整句可统一相乘后再相除。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def countAnagrams(self, s):
        mod = 1000000007
        length = product = 1
        denominator = 1
        counts = Counter()
        for c in s:
            if c == " ":
                counts.clear()
                length = 1
            else:
                counts[c] += 1
                product = product * length % mod
                denominator = denominator * counts[c] % mod
                length += 1
        return product * pow(denominator, mod - 2, mod) % mod
```

时间为 O(n + log P)，P 为题目模数，辅助空间为 O(Σ)，Σ 为单词内不同字母数。

## 边界与验证

相同字母在不同单词里需各自计数。模数为质数且大于每个计数，分母在模下可逆。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

哈希表 · 数学 · 字符串 · 组合数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
