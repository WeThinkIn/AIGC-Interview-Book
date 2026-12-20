# 225. 用队列实现栈

[力扣中国站原题](https://leetcode.cn/problems/implement-stack-using-queues/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0201-0300.md)

[本题判题记录](https://leetcode.cn/problems/implement-stack-using-queues/submissions/764042851/)已核对 22/22 个用例。运行时间 0 ms，击败 **100.00%**，内存 19.5 MB，击败 5.48%。 [查看同语言对比](../../官方判题.md)

只用标准队列操作实现后进先出的栈。

## 单队列入栈后轮转旧元素

新值从队尾加入后，将之前的每个元素依次从队首取出并放回队尾。读取和删除栈顶都在队首进行。

## 为什么成立

旋转后新值到达队首，旧元素间的相对顺序不变，因此队列从前往后始终对应从栈顶到栈底的顺序。

## Python 3 实现

```python
from collections import deque


class MyStack:
    def __init__(self):
        self.q = deque()

    def push(self, x):
        self.q.append(x)
        for _ in range(len(self.q) - 1):
            self.q.append(self.q.popleft())

    def pop(self):
        return self.q.popleft()

    def top(self):
        return self.q[0]

    def empty(self):
        return not self.q
```

时间为 入栈 O(n)，其余操作 O(1)，辅助空间为 O(n)。

## 边界与验证

只轮转插入前的队列长度。多移动一次会把新元素送回队尾。

本地通过 1 组公开输入和 100 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

栈 · 设计 · 队列

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
