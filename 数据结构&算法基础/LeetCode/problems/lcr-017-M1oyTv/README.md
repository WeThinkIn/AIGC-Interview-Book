# LCR 017. 最小覆盖子串

[力扣中国站原题](https://leetcode.cn/problems/M1oyTv/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

在文本 s 中找最短连续片段，使它按重数覆盖模式串 t 中的全部字符。

## 缺少的字符份数归零后再收缩

缺口表从 t 的频次开始递减，负数表示多余。只在加入仍有缺口的字符时减少总缺口。全部凑齐后，左端跳过无关或多余的字符，记录当前答案，再主动移走一个必需字符。

## 为什么成立

第一次停下的左端不可再右移，否则会缺少该字符。这样得到当前右端的最短覆盖区间。继续保留这个左端只会使下一轮更长，所以可以移除它并寻找下一个覆盖。d 为模式串不同字符数。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def minWindow(self, s: str, t: str) -> str:
        if not t or len(t) > len(s):
            return ""
        need = Counter(t)
        missing, left = len(t), 0
        start, size = 0, len(s) + 1
        for end, char in enumerate(s, 1):
            if char not in need:
                continue
            if need[char] > 0:
                missing -= 1
            need[char] -= 1
            if missing:
                continue
            while s[left] not in need or need[s[left]] < 0:
                if s[left] in need:
                    need[s[left]] += 1
                left += 1
            if end - left < size:
                start, size = left, end - left
            need[s[left]] += 1
            left += 1
            missing += 1
        return s[start : start + size] if size <= len(s) else ""
```

时间为 期望 O(n + m)，辅助空间为 O(d) 加返回子串。

## 边界与验证

若 t 为 AAB，只有一个 A 的窗口仍然不够。右端采用开区间，长度应为 end−left。

本地通过 3 组公开输入和 45 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

哈希表 · 字符串 · 滑动窗口

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
