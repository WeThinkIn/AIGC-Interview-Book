# 1859. 将句子排序

[力扣中国站原题](https://leetcode.cn/problems/sorting-the-sentence/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1801-1900.md)

每个单词尾部附有原句中的位置，给定乱序句子还原原文。

## 用末位编号还原每个单词的位置

按空格拆分，读取词尾数字并减一作为下标，把去掉数字的单词放入对应槽位。最后以空格连接。

## 为什么成立

每个编号恰好出现一次，并且明确指定原句位置。逐个放回后所有槽位都对应正确的单词。

## Python 3 实现

```python
class Solution:
    def sortSentence(self, s):
        parts = s.split()
        out = [""] * len(parts)
        for w in parts:
            out[int(w[-1]) - 1] = w[:-1]
        return " ".join(out)
```

时间为 O(n)，n 为句子长度，辅助空间为 O(n)。

## 边界与验证

单词数不超过九，每个编号只占一个字符。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字符串 · 冒泡排序 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
