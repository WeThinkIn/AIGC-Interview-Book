# 722. 删除注释

[力扣中国站原题](https://leetcode.cn/problems/remove-comments/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0701-0800.md)

[本题判题记录](https://leetcode.cn/problems/remove-comments/submissions/764155160/)已核对 55/55 个用例。运行时间 1 ms，击败 **7.69%**，内存 19.1 MB，击败 61.54%。 [查看同语言对比](../../官方判题.md)

删除行注释和跨行块注释，拼回被块注释分隔的代码。

## 从左至右一次识别两类注释

先用换行符还原完整文本。按最早出现的注释起点匹配，行注释停在换行前，块注释通过非贪婪匹配停在第一个结束标记后。

## 为什么成立

一次匹配会消费整个注释，内部形似另一类起点的字符不会再次参与匹配。块内换行也被一起删除，因此前后两段代码会自然接合。

## Python 3 实现

```python
import re


class Solution:
    def removeComments(self, source):
        text = "\n".join(source)
        clean = re.sub(r"//[^\n]*|/\*[\s\S]*?\*/", "", text)
        return [line for line in clean.split("\n") if line]
```

时间为 O(L)，L 为总字符数，题设块注释均闭合，辅助空间为 O(L)。

## 边界与验证

纯空格行仍然有字符，不能做去空白处理。只有完全空的行需要丢弃。

本地通过 2 组公开输入和 8 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
