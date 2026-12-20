# 1078. Bigram 分词

[力扣中国站原题](https://leetcode.cn/problems/occurrences-after-bigram/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1001-1100.md)

按原文次序返回紧跟在指定两个连续单词后面的所有词。

## 逐个检查候选词的两个前驱

按空格拆分文本，从第三个词开始检查前两项是否恰好等于指定的第一词和第二词。

## 为什么成立

每一个符合条件的三元组都有唯一的末词位置，按该位置从左到右检查即可覆盖全部出现。

## Python 3 实现

```python
class Solution:
    def findOcurrences(self, text, first, second):
        words = text.split()
        return [
            words[i]
            for i in range(2, len(words))
            if words[i - 2] == first and words[i - 1] == second
        ]
```

时间为 O(S)，辅助空间为 O(S)。

## 边界与验证

相邻匹配可以重叠，同一个结果词也可以输出多次。S 为文本总长度。

本地通过 2 组公开输入和 72 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
