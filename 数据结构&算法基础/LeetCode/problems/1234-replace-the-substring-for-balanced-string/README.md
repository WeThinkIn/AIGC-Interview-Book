# 1234. 替换子串得到平衡字符串

[力扣中国站原题](https://leetcode.cn/problems/replace-the-substring-for-balanced-string/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1201-1300.md)

替换一个连续子串，使四种指定字母在整个字符串中各占四分之一，求最短替换长度。

## 维护待替换窗口外的四种字符频次

先把全串出现次数作为窗口外计数。向右扩展时扣去新进入窗口的字符，一旦外部四项都不超额，就持续缩短左边界并更新答案。

## 为什么成立

窗口外无法修改，任一字母超过目标都会使替换无解。反过来，外部全不超额时，各字母的缺额之和恰等于窗口长度，总能填满。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def balancedString(self, s):
        count = Counter(s)
        goal = len(s) // 4
        if max(count.values()) == goal:
            return 0
        left = 0
        best = len(s)
        for right, c in enumerate(s):
            count[c] -= 1
            while max(count.values()) <= goal:
                best = min(best, right - left + 1)
                count[s[left]] += 1
                left += 1
        return best
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

原串已平衡时返回零，避免试图从空窗口继续收缩。字母表固定为四个字符。

本地通过 3 组公开输入和 72 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字符串 · 滑动窗口

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
