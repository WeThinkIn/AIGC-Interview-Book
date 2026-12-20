# 1823. 找出游戏的获胜者

[力扣中国站原题](https://leetcode.cn/problems/find-the-winner-of-the-circular-game/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1801-1900.md)

多人围成一圈按固定人数报数淘汰，求最后留下者的编号。

## 倒推约瑟夫环中的获胜者下标

先用零下标表示只剩一人的结果。逐步恢复到更大的环，把旧答案加 k 并对当前人数取余。

## 为什么成立

第一次淘汰的下标为 k−1 对人数取余，下一轮从下标 k 开始。将这个位置当作小环的零号位，映回大环时正好需要加 k。

## Python 3 实现

```python
class Solution:
    def findTheWinner(self, n, k):
        winner = 0
        for size in range(2, n + 1):
            winner = (winner + k) % size
        return winner + 1
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

最终编号从一开始，返回时加一。只有一个人时无需进入循环。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

递归 · 队列 · 数组 · 数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
