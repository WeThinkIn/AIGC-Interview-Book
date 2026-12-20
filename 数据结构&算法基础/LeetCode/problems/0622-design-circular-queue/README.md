# 622. 设计循环队列

[力扣中国站原题](https://leetcode.cn/problems/design-circular-queue/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0601-0700.md)

[本题判题记录](https://leetcode.cn/problems/design-circular-queue/submissions/764149729/)已核对 59/59 个用例。运行时间 15 ms，击败 **9.89%**，内存 19.5 MB，击败 98.06%。 [查看同语言对比](../../官方判题.md)

用固定容量数组实现循环队列的插入、删除和首尾查询。

## 用首位与长度管理环形数组

保存队首位置和有效长度，第 i 项的物理下标等于首位加 i 后对容量取模。入队写在末项之后，出队只移动队首。

## 为什么成立

有效元素始终连续地分布在环形下标区间内。长度为零和容量分别代表空与满，所以不必牺牲一格来区分这两种状态。

## Python 3 实现

```python
class MyCircularQueue:
    def __init__(self, k):
        self.data = [0] * k
        self.first = self.size = 0

    def enQueue(self, value):
        if self.isFull():
            return False
        self.data[(self.first + self.size) % len(self.data)] = value
        self.size += 1
        return True

    def deQueue(self):
        if self.isEmpty():
            return False
        self.first = (self.first + 1) % len(self.data)
        self.size -= 1
        return True

    def Front(self):
        return self.data[self.first] if self.size else -1

    def Rear(self):
        return (
            self.data[(self.first + self.size - 1) % len(self.data)]
            if self.size
            else -1
        )

    def isEmpty(self):
        return self.size == 0

    def isFull(self):
        return self.size == len(self.data)
```

时间为 初始化 O(k)，单次操作 O(1)，辅助空间为 O(k)。

## 边界与验证

空队查询返回负一，失败操作不改变首位与长度。未调用内置队列库。

本地通过 1 组公开输入和 52 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

设计 · 队列 · 数组 · 链表

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
