# 2526. 找到数据流中的连续整数

[力扣中国站原题](https://leetcode.cn/problems/find-consecutive-integers-from-a-data-stream/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2501-2600.md)

每接收一个整数，就判断最近 k 个值是否全部等于指定目标。

## 维护连续命中目标值的后缀长度

只保存当前连续等于目标的后缀长度。新数命中就加一，不命中就清零，最后将长度和 k 比较。

## 为什么成立

最近 k 项全部命中当且仅当当前同值后缀长度至少是 k。后缀变化完全由最新元素决定，因此无需保存整个历史窗口。

## Python 3 实现

```python
class DataStream:
    def __init__(self, value, k):
        self.value = value
        self.k = k
        self.run = 0

    def consec(self, num):
        self.run = self.run + 1 if num == self.value else 0
        return self.run >= self.k
```

时间为 每次操作 O(1)，辅助空间为 O(1)。

## 边界与验证

数据还未达到 k 项时不能返回真。连续命中超过 k 次后仍应保持真。

本地通过 1 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

设计 · 队列 · 哈希表 · 计数

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
