# LCR 041. 数据流中的移动平均值

[力扣中国站原题](https://leetcode.cn/problems/qIsx9U/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

对按顺序到达的数值，返回最近至多 k 个值的平均数。

## 维护最近若干数的总和

双端队列保存当前窗口，右端加入新值，超过容量时移除最早的数。同步更新窗口之和。

## 为什么成立

更新后队列恰好包含最后 k 个数，若总数不足则保留全部。总和加进来的值、减出去的值，与当前队列完全对应。

## Python 3 实现

```python
from collections import deque


class MovingAverage:
    def __init__(self, size):
        self.width = size
        self.window = deque()
        self.total = 0

    def next(self, val):
        self.window.append(val)
        self.total += val
        if len(self.window) > self.width:
            self.total -= self.window.popleft()
        return self.total / len(self.window)
```

时间为 每次 O(1)，辅助空间为 O(k)。

## 边界与验证

开始阶段用已有元素个数作除数，不能始终除以窗口上限。

本地通过 1 组公开输入和 100 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

设计 · 队列 · 数组 · 数据流

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
