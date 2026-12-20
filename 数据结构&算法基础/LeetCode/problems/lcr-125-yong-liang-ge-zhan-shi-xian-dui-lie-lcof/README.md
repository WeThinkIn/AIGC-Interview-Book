# LCR 125. 图书整理 II

[力扣中国站原题](https://leetcode.cn/problems/yong-liang-ge-zhan-shi-xian-dui-lie-lcof/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

只用两个栈实现从队尾加入元素与从队首取出元素的队列。

## 两个栈分管新入队元素和待出队元素

新元素放在输入栈中。删除时若输出栈为空，就将输入栈逐个弹出并压入输出栈，再从输出栈顶取值。

## 为什么成立

连续两次栈操作把顺序反转，最早加入的元素到达输出栈顶。每个元素至多转移一次，因此总操作次数与加入和移除的次数成正比。

## Python 3 实现

```python
class CQueue:
    def __init__(self):
        self.inbox = []
        self.outbox = []

    def appendTail(self, value):
        self.inbox.append(value)

    def deleteHead(self):
        if not self.outbox:
            while self.inbox:
                self.outbox.append(self.inbox.pop())
        return self.outbox.pop() if self.outbox else -1
```

时间为 每次摊还 O(1)，辅助空间为 O(n)。

## 边界与验证

输出栈还有元素时不能提前转移新元素，否则会让后入队的元素排到前面。空队列删除时返回 −1。

本地通过 1 组公开输入和 70 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

栈 · 设计 · 队列

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
