# 895. 最大频率栈

[力扣中国站原题](https://leetcode.cn/problems/maximum-frequency-stack/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0801-0900.md)

设计按最高出现次数弹出的栈，出现次数相同时优先弹出最近压入者。

## 按达到的频次分层入栈

每次压入时把值放入它刚达到的频次层。弹出最高非空层的末项，频次减一，并在这一层变空时移除该层。

## 为什么成立

对于出现 f 次的值，第一层到第 f 层各保留一次对应的到达记录。最高层的最后一条记录来自当前最高频值中最近压入的一次，撤销它后下一层的旧记录仍准确。

## Python 3 实现

```python
from collections import defaultdict


class FreqStack:
    def __init__(self):
        self.freq = defaultdict(int)
        self.levels = [[]]

    def push(self, val):
        self.freq[val] += 1
        f = self.freq[val]
        if f == len(self.levels):
            self.levels.append([])
        self.levels[f].append(val)

    def pop(self):
        x = self.levels[-1].pop()
        if not self.levels[-1]:
            self.levels.pop()
        self.freq[x] -= 1
        if not self.freq[x]:
            del self.freq[x]
        return x
```

时间为 单次摊还 O(1)，辅助空间为 O(n)，n 为当前未弹出的元素个数。

## 边界与验证

降频时无需重新追加到下一层，重新追加反而会破坏按时间打破平局的规则。

本地通过 1 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

栈 · 设计 · 哈希表 · 有序集合

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
