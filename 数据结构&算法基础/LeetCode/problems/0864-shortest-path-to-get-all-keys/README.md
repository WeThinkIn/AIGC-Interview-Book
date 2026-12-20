# 864. 获取所有钥匙的最短路径

[力扣中国站原题](https://leetcode.cn/problems/shortest-path-to-get-all-keys/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0801-0900.md)

在给定字母与障碍组成的网格中，按通行规则求集齐全部小写字母的最少步数。

## 把已收集字母的位集并入网格状态

网格位置之外，再保存已经收集的小写字母集合。每次走一步前检查目标格是否合法，到达小写字母时更新对应位，按新状态入队。

## 为什么成立

位置和已收集集合完全决定后续可行移动。每一步等长，广搜第一次取出已收集完整集合的状态时走过的距离就是最短距离。

## Python 3 实现

```python
from collections import deque


class Solution:
    def shortestPathAllKeys(self, grid):
        m, n = len(grid), len(grid[0])
        target = 0
        for i, row in enumerate(grid):
            for j, c in enumerate(row):
                if c == "@":
                    start = (i, j, 0)
                elif "a" <= c <= "f":
                    target |= 1 << (ord(c) - 97)
        q = deque([start])
        seen = {start}
        distance = 0
        while q:
            for _ in range(len(q)):
                i, j, mask = q.popleft()
                if mask == target:
                    return distance
                for x, y in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
                    if not (0 <= x < m and 0 <= y < n):
                        continue
                    c = grid[x][y]
                    if c == "#" or (
                        "A" <= c <= "F" and not mask & (1 << (ord(c) - 65))
                    ):
                        continue
                    new = mask | (1 << (ord(c) - 97)) if "a" <= c <= "f" else mask
                    state = (x, y, new)
                    if state not in seen:
                        seen.add(state)
                        q.append(state)
            distance += 1
        return -1
```

时间为 O(mn·2ᵏ)，k 为钥匙种数，辅助空间为 O(mn·2ᵏ)。

## 边界与验证

同一位置在收集不同字母后可能有不同选择，不能仅用二维数组去重。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 广度优先搜索 · 数组 · 矩阵

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
