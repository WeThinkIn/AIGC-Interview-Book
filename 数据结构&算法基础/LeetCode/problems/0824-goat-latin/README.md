# 824. 山羊拉丁文

[力扣中国站原题](https://leetcode.cn/problems/goat-latin/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0801-0900.md)

按照元音开头与否和单词所在位置改写英文句子。

## 依次处理词首并追加位置后缀

按从一开始的词序遍历。辅音开头时把首字母移到末尾，所有词都再拼上 ma 以及与序号相同数量的 a。

## 为什么成立

每个词的转换只和自身的首字母及原始序号有关，独立转换后按顺序连接就是整句结果。

## Python 3 实现

```python
class Solution:
    def toGoatLatin(self, sentence):
        out = []
        for i, w in enumerate(sentence.split(), 1):
            if w[0] not in "aeiouAEIOU":
                w = w[1:] + w[0]
            out.append(w + "ma" + "a" * i)
        return " ".join(out)
```

时间为 O(L+k²)，k 为单词数，L 为原句长度，辅助空间为 O(L+k²)。

## 边界与验证

大写元音也应保留原位。新增后缀的总长度随单词数呈平方增长。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
