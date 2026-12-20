# 820. 单词的压缩编码

[力扣中国站原题](https://leetcode.cn/problems/short-encoding-of-words/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0801-0900.md)

用带结束标记的单一字符串编码所有单词，求最短编码长度。

## 去除能借用长词结尾的所有真后缀

去重后，枚举每个单词的全部非空真后缀，将它们从集合中删除。最后每个剩余单词占自身长度再加一个分隔符。

## 为什么成立

两个单词能共享一个结束符时，较短的必须是较长者的后缀。剩下的词彼此无法共享结束符，分别写出已经达到下界。

## Python 3 实现

```python
class Solution:
    def minimumLengthEncoding(self, words):
        needed = set(words)
        for word in words:
            for i in range(1, len(word)):
                needed.discard(word[i:])
        return sum(len(word) + 1 for word in needed)
```

时间为 期望 O(∑Lᵢ²)，辅助空间为 O(n+L)。

## 边界与验证

后缀长度从一到词长减一，不能删掉单词本身。L 是最大词长，题目中单词很短。

本地通过 2 组公开输入和 90 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字典树 · 数组 · 哈希表 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
