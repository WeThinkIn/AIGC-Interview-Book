# 773. 滑动谜题

[力扣中国站原题](https://leetcode.cn/problems/sliding-puzzle/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0701-0800.md)

移动空格与相邻数字交换，使棋盘达到指定排列，求最少交换次数。

## 在六个格子的排列图上广度优先搜索

把两行棋盘串成元组，预先列出每个空格位置可以交换的下标。按移动次数分层枚举状态并在入队时去重。

## 为什么成立

一次合法移动对应状态图中的一条等权边。广搜首次到达目标时得到最短路，所有可达状态耗尽仍没达到就无解。

## Python 3 实现

```python
from collections import deque


class Solution:
    def slidingPuzzle(self, board):
        start = tuple(board[0] + board[1])
        goal = (1, 2, 3, 4, 5, 0)
        links = ((1, 3), (0, 2, 4), (1, 5), (0, 4), (1, 3, 5), (2, 4))
        q = deque([(start, start.index(0), 0)])
        seen = {start}
        while q:
            state, i, steps = q.popleft()
            if state == goal:
                return steps
            a = list(state)
            for j in links[i]:
                a[i], a[j] = a[j], a[i]
                nxt = tuple(a)
                if nxt not in seen:
                    seen.add(nxt)
                    q.append((nxt, j, steps + 1))
                a[i], a[j] = a[j], a[i]
        return -1
```

时间为 O(6!·6) 上界，棋盘大小固定，辅助空间为 O(6!·6) 上界。

## 边界与验证

生成一个邻居后要立即撤销交换，避免下一次从错误的棋盘出发。

本地通过 3 组公开输入和 45 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

广度优先搜索 · 记忆化 · 数组 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
