# 1592. 重新排列单词间的空格

[力扣中国站原题](https://leetcode.cn/problems/rearrange-spaces-between-words/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1501-1600.md)

保持单词原顺序，把已有空格尽量平均分给相邻单词的间隙，剩余部分接在最后。

## 整除分配单词间空格并把余数放在末尾

拆分出所有单词并计数原文空格。用空格总数除以间隙数，商作为每段分隔长度，余数作为尾随长度。

## 为什么成立

等量分配时每个间隙都不能超过整除的商。按商分配后总空格数与原文之差就是余数，拼接后长度不变。

## Python 3 实现

```python
class Solution:
    def reorderSpaces(self, text):
        words = text.split()
        spaces = text.count(" ")
        gap, tail = divmod(spaces, len(words) - 1) if len(words) > 1 else (0, spaces)
        return (" " * gap).join(words) + " " * tail
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

只有一个单词时没有间隙，全部空格都应放在末尾。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
