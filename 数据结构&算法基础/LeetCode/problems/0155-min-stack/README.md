# 155. 最小栈

[中国站原题](https://leetcode.cn/problems/min-stack/) · 栈 · 中等 · [Python 3 源码](solution.py) · [题单](../../README.md)

[本题判题记录](https://leetcode.cn/problems/min-stack/submissions/764029867/)已核对 46/46 个用例。运行时间 96 ms，击败 **75.27%**，内存 31.3 MB，击败 59.32%。 [查看同语言对比](../../官方判题.md)

实现入栈、弹栈、读取栈顶和读取当前最小值。

## 用第二个栈保留历次最小值

主栈保存所有值，新值小于或等于当前最小时也压入最小值栈。弹出的值若恰好等于最小值栈顶，就同步删除一项。

## 为什么成立

每次创下或追平最小值时都保存一次记录。该元素被弹出时，之前被它遮住的最小值恢复到栈顶，所以读取最小值不需要重新遍历。

## Python 3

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

本地已核对 1 组公开输入和 45 组补充用例。已核对力扣中国站的判题结果。 [核对记录](verification.json)

[上一题 · 有效的括号](../0020-valid-parentheses/README.md) · [下一题 · 字符串解码](../0394-decode-string/README.md)
