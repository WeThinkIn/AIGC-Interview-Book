# LCR 148. 验证图书取出顺序

[力扣中国站原题](https://leetcode.cn/problems/zhan-de-ya-ru-dan-chu-xu-lie-lcof/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

给定互异编号的入栈顺序与目标出栈顺序，判断是否能够合法地完成。

## 每次入栈后尽量执行目标序列中的出栈

依次压入输入编号，只要栈顶等于下一个应取出的编号就立即弹出并移动目标指针。最后检查栈和输出序列是否同时耗尽。

## 为什么成立

编号互异，遇到目标栈顶后若继续压入其他编号，它们会挡住当前目标。因此立刻弹出是任何可行序列都能执行的操作。

## Python 3 实现

```python
class Solution:
    def validateBookSequences(self, putIn, takeOut):
        stack = []
        j = 0
        for value in putIn:
            stack.append(value)
            while stack and j < len(takeOut) and stack[-1] == takeOut[j]:
                stack.pop()
                j += 1
        return j == len(takeOut) and not stack
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

每次压入后可能连续弹出多项，必须重复检查栈顶。

本地通过 2 组公开输入和 70 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

栈 · 数组 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
