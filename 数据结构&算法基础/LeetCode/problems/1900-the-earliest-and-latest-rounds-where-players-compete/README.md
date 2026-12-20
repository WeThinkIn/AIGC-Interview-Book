# 1900. 最佳运动员的比拼回合

[力扣中国站原题](https://leetcode.cn/problems/the-earliest-and-latest-rounds-where-players-compete/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1801-1900.md)

每轮首尾配对并按原编号重排胜者，求两名必胜选手可能相遇的最早和最晚轮次。

## 逐场合并两位种子选手下一轮的可能名次

当前两人位置和等于人数加一时直接相遇。否则逐对枚举胜者，只记录胜者分别是否排在两人之前，合并所有可能的下一轮名次，再递归取最早和最晚。

## 为什么成立

其他选手胜负自由，下一轮对阵只依赖剩余人数和两位选手的新排名。每一场要么胜者固定，要么两人皆可获胜，累加两种名次增量覆盖全部组合。相同排名无需重复求解。

## Python 3 实现

```python
from functools import lru_cache


class Solution:
    def earliestAndLatest(self, n, firstPlayer, secondPlayer):
        @lru_cache(None)
        def play(size, a, b):
            if a + b == size + 1:
                return 1, 1
            if a + b > size + 1:
                return play(size, size + 1 - b, size + 1 - a)
            ranks = {(1, 1)}
            for i in range(1, (size + 1) // 2 + 1):
                j = size + 1 - i
                choices = (a,) if a in (i, j) else (b,) if b in (i, j) else (i, j)
                increments = {(x < a, x < b) for x in choices}
                ranks = {(u + du, v + dv) for u, v in ranks for du, dv in increments}
            rounds = [play((size + 1) // 2, u, v) for u, v in ranks]
            return 1 + min(x for x, _ in rounds), 1 + max(y for _, y in rounds)

        return list(play(n, firstPlayer, secondPlayer))
```

时间为 O(n⁵) 保守上界，辅助空间为 O(n² log n) 保守上界。

## 边界与验证

奇数人时中间选手自动晋级且只计一次。整体镜像不会改变相遇轮次，可复用镜像状态。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

记忆化 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
