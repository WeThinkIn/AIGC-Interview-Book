# 1816. 截断句子

[力扣中国站原题](https://leetcode.cn/problems/truncate-sentence/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1801-1900.md)

截取句子的前 k 个单词，保留它们之间的空格。

## 找到第 k 个单词后的分隔符

从上一次找到的空格后一位继续寻找分隔符，遇到第 k 个空格就取此前的前缀。

## 为什么成立

单词之间恰好只有一个空格，前 k 个单词的结束边界就是第 k 个空格或原串末尾。扫描区间彼此不重叠。

## Python 3 实现

```python
class Solution:
    def truncateSentence(self, s, k):
        pos = -1
        for _ in range(k):
            pos = s.find(" ", pos + 1)
            if pos < 0:
                return s
        return s[:pos]
```

时间为 O(n)，辅助空间为 O(1)，不计输出。

## 边界与验证

如果需要保留全部单词，找不到最后一个空格时返回原串。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
