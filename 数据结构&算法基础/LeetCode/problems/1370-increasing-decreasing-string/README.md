# 1370. 上升下降字符串

[力扣中国站原题](https://leetcode.cn/problems/increasing-decreasing-string/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1301-1400.md)

按严格递增、严格递减交替取出剩余字符，直到所有字符都被取完。

## 交替扫描升序和降序字母表

先为各字符计数。每轮按当前方向扫描字母表，每个仍有余量的字符取一次，然后反转扫描方向。

## 为什么成立

一次严格递增扫描恰好会按升序取遍当前还存在的每一种字符，递减扫描同理。一次取走一个副本使频次始终反映剩余字符。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def sortString(self, s):
        freq = Counter(s)
        chars = sorted(freq)
        out = []
        while len(out) < len(s):
            for c in chars:
                if freq[c]:
                    freq[c] -= 1
                    out.append(c)
            chars.reverse()
        return "".join(out)
```

时间为 O(26n)，辅助空间为 O(26)，另需 O(n) 拼接输出。

## 边界与验证

只有一种字母时每轮取一个。转向后的首字符可以和上一轮最后一个字符相同。

本地通过 2 组公开输入和 84 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

哈希表 · 字符串 · 计数

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
