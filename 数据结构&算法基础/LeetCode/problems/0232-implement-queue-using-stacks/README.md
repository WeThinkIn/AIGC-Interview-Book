# 232. 用栈实现队列

[力扣中国站原题](https://leetcode.cn/problems/implement-queue-using-stacks/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0201-0300.md)

[本题判题记录](https://leetcode.cn/problems/implement-queue-using-stacks/submissions/764043127/)已核对 23/23 个用例。运行时间 0 ms，击败 **100.00%**，内存 19.4 MB，击败 17.52%。 [查看同语言对比](../../官方判题.md)

只用栈操作实现先进先出的队列。

## 两个栈按需翻转队列

新元素压入输入栈。要读或删除队首时，若输出栈已空，就把输入栈全部弹出并压入输出栈。

## 为什么成立

一次倒栈使最早到达的元素位于输出栈顶，且输出栈中所有元素都早于下一批输入。每个元素最多经历一次倒栈，总操作量与元素数成正比。

## Python 3 实现

```python
class MyQueue:
    def __init__(self):
        self.ins = []
        self.out = []

    def push(self, x):
        self.ins.append(x)

    def _ready(self):
        if not self.out:
            while self.ins:
                self.out.append(self.ins.pop())

    def pop(self):
        self._ready()
        return self.out.pop()

    def peek(self):
        self._ready()
        return self.out[-1]

    def empty(self):
        return not self.ins and not self.out
```

时间为 每次操作均摊 O(1)，单次最坏 O(n)，辅助空间为 O(n)。

## 边界与验证

输出栈未空时不能倒入新元素，否则新批次会排在旧元素之前。判空也须同时检查两个栈。

本地通过 1 组公开输入和 100 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

栈 · 设计 · 队列

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
