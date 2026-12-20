# LCR 147. 最小栈

[力扣中国站原题](https://leetcode.cn/problems/bao-han-minhan-shu-de-zhan-lcof/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

实现入栈、弹栈、读取栈顶和读取当前最小值。

## 用第二个栈保留历次最小值

主栈保存所有值，新值小于或等于当前最小时也压入最小值栈。弹出的值若恰好等于最小值栈顶，就同步删除一项。

## 为什么成立

每次创下或追平最小值时都保存一次记录。该元素被弹出时，之前被它遮住的最小值恢复到栈顶，所以读取最小值不需要重新遍历。

## Python 3 实现

```python
class MinStack:
    def __init__(self):
        self.values = []
        self.mins = []

    def push(self, value: int) -> None:
        self.values.append(value)
        if not self.mins or value <= self.mins[-1]:
            self.mins.append(value)

    def pop(self) -> None:
        if self.values.pop() == self.mins[-1]:
            self.mins.pop()

    def top(self) -> int:
        return self.values[-1]

    def getMin(self) -> int:
        return self.mins[-1]
```

时间为 每次摊销 O(1)，辅助空间为 O(n)。

## 边界与验证

连续压入两个 2 再弹出一次，最小值仍应为 2。只在严格变小时记录会丢掉重复最小值。

本地通过 1 组公开输入和 45 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

栈 · 设计

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
