# 844. 比较含退格的字符串

[力扣中国站原题](https://leetcode.cn/problems/backspace-string-compare/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0801-0900.md)

比较两个带退格操作的字符串最终留下的文本。

## 逆向跳过已被删除的字符

从右往左遍历，读到退格时积累待删除次数，读到普通字符时先抵消一次待删除操作，没有待删除时才输出。

## 为什么成立

逆向扫描时尚未抵消的退格都会作用在更靠左的字符上，遇到的第一个普通字符就是下一个被删对象。两个逆序输出完全相等当且仅当原结果相等。

## Python 3 实现

```python
from itertools import zip_longest


class Solution:
    def backspaceCompare(self, s, t):
        def letters(w):
            skip = 0
            for c in reversed(w):
                if c == "#":
                    skip += 1
                elif skip:
                    skip -= 1
                else:
                    yield c

        return all(a == b for a, b in zip_longest(letters(s), letters(t)))
```

时间为 O(m+n)，辅助空间为 O(1)。

## 边界与验证

两个结果长度可能不同，使用能保留较长一侧剩余项的配对方式。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

栈 · 双指针 · 字符串 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
