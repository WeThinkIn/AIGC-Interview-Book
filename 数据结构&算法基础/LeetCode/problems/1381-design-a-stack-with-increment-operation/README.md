# 1381. 设计一个支持增量操作的栈

[力扣中国站原题](https://leetcode.cn/problems/design-a-stack-with-increment-operation/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1301-1400.md)

实现容量有限的栈，允许一次把栈底的若干项都增加相同数值。

## 把栈底区间增量延迟到弹栈时传递

只在受影响的最高位置记录增量。弹出时兑现该位置的增量，并将同一数值传给下面一项。

## 为什么成立

每笔增量对应从栈底到其记录位置的整个前缀。弹出最高位置后，剩余受影响范围正好缩短一项，把标记下移即可维持定义。

## Python 3 实现

```python
class CustomStack:
    def __init__(self, maxSize):
        self.capacity = maxSize
        self.values = []
        self.bonus = []

    def push(self, x):
        if len(self.values) < self.capacity:
            self.values.append(x)
            self.bonus.append(0)

    def pop(self):
        if not self.values:
            return -1
        change = self.bonus.pop()
        if self.bonus:
            self.bonus[-1] += change
        return self.values.pop() + change

    def increment(self, k, val):
        p = min(k, len(self.bonus))
        if p:
            self.bonus[p - 1] += val
```

时间为 各操作均摊 O(1)，辅助空间为 O(maxSize)。

## 边界与验证

栈满时忽略压入，空栈弹出返回负一。新压入的值不继承旧的增量。

本地通过 1 组公开输入和 84 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

栈 · 设计 · 数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
