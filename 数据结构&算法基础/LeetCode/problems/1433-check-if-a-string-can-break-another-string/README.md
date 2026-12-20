# 1433. 检查一个字符串是否可以打破另一个字符串

[力扣中国站原题](https://leetcode.cn/problems/check-if-a-string-can-break-another-string/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1401-1500.md)

判断能否重排两个等长字符串，使其中一个在所有位置上的字符都不小于另一个。

## 比较字母累计频数的偏差方向

从最小字母到最大字母累计两个串的频数差，检查差值是否曾分别为正和为负。

## 为什么成立

若第一串逐位不小于第二串，则任何字母阈值以下，第一串中的数量都不会更多。反过来，累计计数始终同向时按升序对齐两串即可实现逐位支配。

## Python 3 实现

```python
class Solution:
    def checkIfCanBreak(self, s1, s2):
        diff = [0] * 26
        for x, y in zip(s1, s2):
            diff[ord(x) - 97] += 1
            diff[ord(y) - 97] -= 1
        balance = 0
        pos = neg = False
        for d in diff:
            balance += d
            if balance > 0:
                pos = True
            elif balance < 0:
                neg = True
            if pos and neg:
                return False
        return True
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

某些阈值处两串数量相等不影响判断。必须有同一个串在所有位置占优。

本地通过 3 组公开输入和 82 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 字符串 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
