# 557. 反转字符串中的单词 III

[力扣中国站原题](https://leetcode.cn/problems/reverse-words-in-a-string-iii/) · 简单 · [主实现](solution.py) · [对照实现](alternative.py) · [同组题目](../../catalog/0501-0600.md)

本次实测优先选用[对照实现](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。[本题判题记录](https://leetcode.cn/problems/reverse-words-in-a-string-iii/submissions/764161427/)已核对 29/29 个用例。运行时间 0 ms，击败 **100.00%**，内存 19.3 MB，击败 95.81%。 [查看同语言对比](../../官方判题.md)

反转句子中每个单词的字符，保留词序和空格。

## 逐词翻转再按空格合并

按空格拆成各段，分别用逆向切片生成结果，再按原来的先后顺序连接。

## 为什么成立

分隔符决定了全部单词边界，翻转不改变各段长度。按原序拼接后每个空格和单词的起点仍在原位。

## Python 3 实现

```python
class Solution:
    def reverseWords(self, s):
        return " ".join(word[::-1] for word in s.split(" "))
```

时间为 O(n)，辅助空间为 O(n)。

## 对照实现 · 先整体逆序，再恢复单词顺序

整体反转字符串，然后按空格切分，把单词列表顺序再反转一次并拼接。

第一次反转使每个词内部和所有词的排列同时逆序。第二次只调整词序，因此每个词内部仍是要求的逆序。

时间为 O(n)，辅助空间为 O(n)。按单个空格切分能保留连续空格对应的空项。

```python
class Solution:
    def reverseWords(self, s):
        return " ".join(s[::-1].split(" ")[::-1])
```

## 边界与验证

使用明确的空格分隔符，单词中的标点与字母一起翻转。

本地通过 2 组公开输入和 50 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

双指针 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
