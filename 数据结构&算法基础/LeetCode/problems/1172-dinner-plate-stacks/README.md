# 1172. 餐盘栈

[力扣中国站原题](https://leetcode.cn/problems/dinner-plate-stacks/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1101-1200.md)

将盘子压到最左侧还有空间的栈，从最右侧非空栈弹出，或从指定栈单独弹出。

## 最小堆管理非满栈，右指针定位最后一个非空栈

堆中每个未满栈的下标只存一次。压满时移出堆，从满栈弹出时放回。普通弹出时向左跳过空栈，压入时更新最右位置。

## 为什么成立

堆顶始终给出最小可用下标。右指针不会落在任何非空栈的左边，跳过尾部空栈后找到的第一个非空位置就是应弹出的栈。

## Python 3 实现

```python
from heapq import heappop, heappush


class DinnerPlates:
    def __init__(self, capacity):
        self.cap = capacity
        self.rows = []
        self.space = []
        self.right = -1

    def push(self, val):
        if not self.space:
            heappush(self.space, len(self.rows))
            self.rows.append([])
        i = self.space[0]
        self.rows[i].append(val)
        if len(self.rows[i]) == self.cap:
            heappop(self.space)
        if i > self.right:
            self.right = i

    def pop(self):
        while self.right >= 0 and not self.rows[self.right]:
            self.right -= 1
        return self.popAtStack(self.right)

    def popAtStack(self, index):
        if not 0 <= index < len(self.rows) or not self.rows[index]:
            return -1
        row = self.rows[index]
        if len(row) == self.cap:
            heappush(self.space, index)
        return row.pop()
```

时间为 push 和指定弹出 O(log(s+1))，普通弹出最坏 O(s+log(s+1))，辅助空间为 O(s+p)。

## 边界与验证

s 为曾经建立的栈数，p 是当前盘子数。空栈仍保留编号，之后能优先补上靠左的空位。

本地通过 1 组公开输入和 70 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

栈 · 设计 · 哈希表 · 堆（优先队列）

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
