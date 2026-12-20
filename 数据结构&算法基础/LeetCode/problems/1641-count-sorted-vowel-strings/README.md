# 1641. 统计字典序元音字符串的数目

[力扣中国站原题](https://leetcode.cn/problems/count-sorted-vowel-strings/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1601-1700.md)

统计由五个元音构成且字典序非递减的长度 n 字符串数。

## 将非降字符串化为五类数量的弱组合

只需决定每个元音使用多少次。五个非负计数和为 n，用四块隔板分隔 n 个相同单位。

## 为什么成立

按字典序排列时，一组计数唯一确定一条字符串。把 n 个单位和四个隔板一起排列并选择隔板位置，就与这些计数组成双射。

## Python 3 实现

```python
from math import comb


class Solution:
    def countVowelStrings(self, n):
        return comb(n + 4, 4)
```

时间为 O(1)，固定字母数和题设整数范围，辅助空间为 O(1)。

## 边界与验证

某个元音可以完全不出现，此时相邻隔板之间的区间允许为空。

本地通过 3 组公开输入和 66 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数学 · 动态规划 · 组合数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
