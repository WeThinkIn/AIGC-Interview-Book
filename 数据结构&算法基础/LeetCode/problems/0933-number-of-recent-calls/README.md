# 933. 最近的请求次数

[力扣中国站原题](https://leetcode.cn/problems/number-of-recent-calls/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0901-1000.md)

每次收到新请求时返回最近 3000 毫秒闭区间内的请求数。

## 按时间淘汰超出窗口的请求

将递增的时间戳加入队尾。只要队首早于下界就移除它，剩余队列长度即为答案。

## 为什么成立

未来查询的下界单调递增，已经失效的请求不可能重新计入。每次请求最多入队、出队各一次。

## Python 3 实现

```python
from collections import deque


class RecentCounter:
    def __init__(self):
        self.times = deque()

    def ping(self, t):
        self.times.append(t)
        while self.times[0] < t - 3000:
            self.times.popleft()
        return len(self.times)
```

时间为 摊还每次 O(1)，辅助空间为 O(w)。

## 边界与验证

恰好在下界的请求仍有效。时间戳为严格递增整数，窗口内至多保留 3001 个值，w 为当前窗口大小。

本地通过 1 组公开输入和 100 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

设计 · 队列 · 数据流

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
