# 1805. 字符串中不同整数的数目

[力扣中国站原题](https://leetcode.cn/problems/number-of-different-integers-in-a-string/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1801-1900.md)

把小写字母视作数字之间的分隔符，求字符串中不同整数的数量。

## 去除连续数字段的前导零后去重

提取所有非空数字段，去掉左侧的零，再把得到的字符串放入集合。

## 为什么成立

正整数去掉前导零后只有唯一的十进制表示。所有只含零的片段被统一映射到空串，这个键没有其他数字会使用。

## Python 3 实现

```python
import re


class Solution:
    def numDifferentIntegers(self, word):
        return len({s.lstrip("0") for s in re.findall(r"[0-9]+", word)})
```

时间为 期望 O(n)，辅助空间为 O(n)。

## 边界与验证

不要把本来就不存在的数字段加入集合。直接用字符串判等可以处理很长的整数。

本地通过 3 组公开输入和 65 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

哈希表 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
