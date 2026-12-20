# 2120. 执行所有后缀指令

[力扣中国站原题](https://leetcode.cn/problems/execution-of-all-suffix-instructions-staying-in-a-grid/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2101-2200.md)

机器人每次从同一格出发，求从每条指令开始连续执行到出界前能走多少步。

## 倒序记录每条边首次越界的时刻

以执行完所有指令的位置为坐标原点，倒推每一步开始前的坐标。分别记录未来第一次出现各行、各列的时刻，用起点到四条边的距离查出首次越界时间。

## 为什么成立

从第 i 步开始，实际位置是固定起点加上两时刻的坐标差。每次只走一格，首次越界必定刚好越过某条边一格。四次查询的最早时刻就是不能执行的那一步。

## Python 3 实现

```python
class Solution:
    def executeInstructions(self, n, startPos, s):
        steps = {"L": (0, -1), "R": (0, 1), "U": (-1, 0), "D": (1, 0)}
        r, c = startPos
        m = len(s)
        ans = [0] * m
        x = y = 0
        rows, cols = {}, {}
        for i in range(m - 1, -1, -1):
            rows[x] = cols[y] = i + 1
            dx, dy = steps[s[i]]
            x -= dx
            y -= dy
            end = min(
                rows.get(x - r - 1, m + 1),
                rows.get(x + n - r, m + 1),
                cols.get(y - c - 1, m + 1),
                cols.get(y + n - c, m + 1),
            )
            ans[i] = end - i - 1
        return ans
```

时间为 O(m)，m 为指令数，辅助空间为 O(m)。

## 边界与验证

越界的指令不能计入。查不到越界时间时用 m+1 作哨兵，边长为一时所有结果均为零。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字符串 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
