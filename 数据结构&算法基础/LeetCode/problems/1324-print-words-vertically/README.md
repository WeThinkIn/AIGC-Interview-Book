# 1324. 竖直打印单词

[力扣中国站原题](https://leetcode.cn/problems/print-words-vertically/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1301-1400.md)

纵向写出句子中的各个单词，生成每一横行的文本，去掉行尾空格。

## 按字符序号转置单词

把单词作为列并行读取，较短列用空格补齐，拼接后只去掉右侧空格。

## 为什么成立

第 i 轮恰好读取每个单词的第 i 个字符，缺位用空格占据对应列，因此所有列在不同输出行中保持对齐。

## Python 3 实现

```python
from itertools import zip_longest


class Solution:
    def printVertically(self, s):
        return ["".join(row).rstrip() for row in zip_longest(*s.split(), fillvalue=" ")]
```

时间为 O(rw)，r 为最长单词长度，w 为单词数，辅助空间为 O(n+w)，不计结果。

## 边界与验证

行首和行内的空格必须保留。读取到最长单词结束为止。

本地通过 3 组公开输入和 84 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 字符串 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
