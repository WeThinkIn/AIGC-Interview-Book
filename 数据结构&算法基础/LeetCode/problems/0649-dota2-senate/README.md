# 649. Dota2 参议院

[力扣中国站原题](https://leetcode.cn/problems/dota2-senate/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0601-0700.md)

[本题判题记录](https://leetcode.cn/problems/dota2-senate/submissions/764151045/)已核对 83/83 个用例。运行时间 15 ms，击败 **48.03%**，内存 19.5 MB，击败 27.61%。 [查看同语言对比](../../官方判题.md)

按循环发言顺序模拟两方互相取消发言资格，求最终获胜方。

## 维护两方下一次发言的时间队列

分别保存两方尚可发言的下标。比较两个队首，先发言者让对面最早发言者离开，自己带着下轮时间重新入队。

## 为什么成立

如果先取消更晚的对手，较早的对手仍可在此之前行动。换成取消最早者不会让对手更早行动。每次比较都减少一人，直到一方耗尽。

## Python 3 实现

```python
from collections import deque


class Solution:
    def predictPartyVictory(self, senate):
        radiant = deque(i for i, c in enumerate(senate) if c == "R")
        dire = deque(i for i, c in enumerate(senate) if c == "D")
        n = len(senate)
        while radiant and dire:
            i, j = radiant.popleft(), dire.popleft()
            if i < j:
                radiant.append(i + n)
            else:
                dire.append(j + n)
        return "Radiant" if radiant else "Dire"
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

重新入队时加原始总人数，不能用当前剩余人数替换。

本地通过 2 组公开输入和 52 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

贪心 · 队列 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
