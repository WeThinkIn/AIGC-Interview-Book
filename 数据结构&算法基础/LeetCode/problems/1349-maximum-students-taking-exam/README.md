# 1349. 参加考试的最大学生数

[力扣中国站原题](https://leetcode.cn/problems/maximum-students-taking-exam/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1301-1400.md)

给出可用和损坏的座位，要求相邻左右、左上、右上不能同时安排考生，求最大人数。

## 按列奇偶把冲突关系拆成二分图

每个冲突对的列号都相差一，故可按列奇偶分成二分图。用增广路求最大匹配，最后用可用座位数减去匹配大小。

## 为什么成立

合法座位集合是冲突图中的独立集，补集是顶点覆盖。由二分图的柯尼希定理，最小顶点覆盖大小等于最大匹配数，故得到最大独立集大小。V 和 E 为可用座位和冲突边数。

## Python 3 实现

```python
class Solution:
    def maxStudents(self, seats):
        m, n = len(seats), len(seats[0])
        adj = {}
        total = 0
        for i in range(m):
            for j in range(n):
                if seats[i][j] == "#":
                    continue
                total += 1
                if j % 2 == 0:
                    adj[i * n + j] = [
                        r * n + c
                        for r in (i - 1, i, i + 1)
                        for c in (j - 1, j + 1)
                        if 0 <= r < m and 0 <= c < n and seats[r][c] == "."
                    ]
        matched = {}

        def augment(u, seen):
            for v in adj[u]:
                if v in seen:
                    continue
                seen.add(v)
                if v not in matched or augment(matched[v], seen):
                    matched[v] = u
                    return True
            return False

        for u in adj:
            augment(u, set())
        return total - len(matched)
```

时间为 O(VE+mn)，辅助空间为 O(V+E)。

## 边界与验证

从偶数列向奇数列连边时，上下两行的斜向位置都要看。正前后同列不会发生冲突。

本地通过 3 组公开输入和 42 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 数组 · 动态规划 · 位掩码

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
