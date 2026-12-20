# 1910. 删除一个字符串中所有出现的给定子字符串

[力扣中国站原题](https://leetcode.cn/problems/remove-all-occurrences-of-a-substring/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1901-2000.md)

不断删除当前字符串最左侧的指定子串，直到不再存在为止。

## 用可回退的 KMP 状态栈删除最左匹配

预处理模式串的前后缀表。逐字符写入栈，并记录每个栈高度对应的匹配长度。一旦匹配完整就同时弹出字符和状态，恢复此前的匹配进度。

## 为什么成立

已经处理好的栈中没有完整模式，追加一个字符后新匹配只可能以它结尾，这也是最早能完成的匹配。删除后恢复旧状态能继续识别跨过删除位置的新匹配。

## Python 3 实现

```python
class Solution:
    def removeOccurrences(self, s, part):
        m = len(part)
        fail = [0] * m
        j = 0
        for i in range(1, m):
            while j and part[i] != part[j]:
                j = fail[j - 1]
            j += part[i] == part[j]
            fail[i] = j
        stack = []
        lens = [0]
        for c in s:
            j = lens[-1]
            while j and c != part[j]:
                j = fail[j - 1]
            j += c == part[j]
            stack.append(c)
            lens.append(j)
            if j == m:
                del stack[-m:]
                del lens[-m:]
        return "".join(stack)
```

时间为 O(n+m)，辅助空间为 O(n+m)。

## 边界与验证

模式可以自重叠。栈底保留匹配长度零的状态，删除全部字符后仍可继续。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

栈 · 字符串 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
