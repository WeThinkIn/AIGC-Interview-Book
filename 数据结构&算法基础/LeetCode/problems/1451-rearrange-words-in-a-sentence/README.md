# 1451. 重新排列句子中的单词

[力扣中国站原题](https://leetcode.cn/problems/rearrange-words-in-a-sentence/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1401-1500.md)

按长度递增重排句中单词，同长度保留原有次序，再调整大小写。

## 按单词长度稳定排序并恢复首字母大写

先把原句变成小写，利用稳定排序只按长度排列单词，重新用空格拼接并将句首大写。

## 为什么成立

稳定排序保证键值相同的元素顺序不变，统一处理大小写后原首词移到句中也满足要求。

## Python 3 实现

```python
class Solution:
    def arrangeWords(self, text):
        return " ".join(sorted(text.lower().split(), key=len)).capitalize()
```

时间为 O(L+n log n)，L 为总字符数，n 为单词数，辅助空间为 O(L)。

## 边界与验证

只有一个词时输出与原句相同。大写只应用于整句首字母。

本地通过 3 组公开输入和 82 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字符串 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
