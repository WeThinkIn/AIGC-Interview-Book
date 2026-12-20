# 806. 写字符串需要的行数

[力扣中国站原题](https://leetcode.cn/problems/number-of-lines-to-write-string/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0801-0900.md)

按字符顺序和给定字宽排版，返回总行数与末行宽度。

## 逐字检查当前行余量

用计数器保留目前行数和本行宽度。加入下一字符会超出一百时，先开新行，再把这个字符的宽度计入。

## 为什么成立

每次换行都发生在下一个完整字符已经无法容纳的最早位置，因而每一行都按顺序容纳了允许的最大前缀。

## Python 3 实现

```python
class Solution:
    def numberOfLines(self, widths, s):
        lines, used = 1, 0
        for c in s:
            w = widths[ord(c) - 97]
            if used + w > 100:
                lines += 1
                used = 0
            used += w
        return [lines, used]
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

刚好写满一百时不提前换行，以免额外计入一个空白行。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
