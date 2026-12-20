# 1071. 字符串的最大公因子

[力扣中国站原题](https://leetcode.cn/problems/greatest-common-divisor-of-strings/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1001-1100.md)

求能够通过自身重复同时构成两个给定字符串的最长公共基本串。

## 先验证拼接可交换，再取长度最大公约数

比较两种拼接顺序。若结果相同，截取第一个字符串中长度等于两串长度最大公约数的前缀。

## 为什么成立

同一基本串的若干重复必然能交换拼接顺序。反过来，若两串可交换，则较短者是较长者的前缀，删去此前缀后仍可交换。按长度做辗转相减，最终相同的单位长度就是最大公约数。

## Python 3 实现

```python
from math import gcd


class Solution:
    def gcdOfStrings(self, str1, str2):
        if str1 + str2 != str2 + str1:
            return ""
        return str1[: gcd(len(str1), len(str2))]
```

时间为 O(m+n)，辅助空间为 O(m+n)。

## 边界与验证

只有长度整除还不够，拼接不相等时没有公共基本串。

本地通过 4 组公开输入和 72 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数学 · 字符串 · 最大公约数 · 欧几里得算法

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
