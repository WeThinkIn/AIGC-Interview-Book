# 901. 股票价格跨度

[力扣中国站原题](https://leetcode.cn/problems/online-stock-span/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0901-1000.md)

逐日报价，计算截至当日连续多少天的价格都没有超过今天。

## 按价格递减保存连续区间

栈内每条记录保存区间末日的价格和区间长度。把不高于今天的栈顶区间全部合并，再压入今天的新区间。

## 为什么成立

每个区间末日都是本区间的最高价，因此弹出的区间可以整段计入。合并后若栈非空，栈顶价格恰好是向前遇到的首个严格更高价。

## Python 3 实现

```python
class StockSpanner:
    def __init__(self):
        self.stack = []

    def next(self, price):
        size = 1
        while self.stack and self.stack[-1][0] <= price:
            size += self.stack.pop()[1]
        self.stack.append((price, size))
        return size
```

时间为 单次均摊 O(1)，辅助空间为 O(n)。

## 边界与验证

相同价格要合并。每天的记录最多压入和弹出一次，严格下降时栈最长。

本地通过 1 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

栈 · 设计 · 数据流 · 单调栈

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
