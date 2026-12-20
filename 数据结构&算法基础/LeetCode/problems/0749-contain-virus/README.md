# 749. 隔离病毒

[力扣中国站原题](https://leetcode.cn/problems/contain-virus/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0701-0800.md)

[本题判题记录](https://leetcode.cn/problems/contain-virus/submissions/764156608/)已核对 32/32 个用例。运行时间 28 ms，击败 **48.78%**，内存 19.9 MB，击败 39.03%。 [查看同语言对比](../../官方判题.md)

在给定网格规则下每轮封闭邻接空格最多的连通块，求累计需要的格边数。

## 按回合统计网格连通块的边界点与边数

先把值为一的格子划分为四向连通块。每块记录未重复的相邻零格和通向这些格子的全部边数，选出本轮目标后才统一更新网格。

## 为什么成立

题目选择依据是不同空格数，费用依据是逐边计数。同一零格可以和一个连通块共享多条边，两个量必须分开计算。先保存全部边界再写回可以保证本轮同步更新。

## Python 3 实现

```python
class Solution:
    def containVirus(self, isInfected):
        m, n = len(isInfected), len(isInfected[0])
        grid = isInfected
        answer = 0
        while True:
            groups = []
            seen = set()
            for i in range(m):
                for j in range(n):
                    if grid[i][j] != 1 or (i, j) in seen:
                        continue
                    area = [(i, j)]
                    seen.add((i, j))
                    border = set()
                    sides = 0
                    for x, y in area:
                        for u, v in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
                            if 0 <= u < m and 0 <= v < n:
                                if grid[u][v] == 0:
                                    sides += 1
                                    border.add((u, v))
                                elif grid[u][v] == 1 and (u, v) not in seen:
                                    area.append((u, v))
                                    seen.add((u, v))
                    groups.append((area, border, sides))
            if not groups:
                break
            chosen = max(range(len(groups)), key=lambda k: len(groups[k][1]))
            area, border, cost = groups.pop(chosen)
            if not border:
                break
            answer += cost
            for x, y in area:
                grid[x][y] = -1
            for _, border, _ in groups:
                for x, y in border:
                    grid[x][y] = 1
        return answer
```

时间为 O(Rmn)，R 为模拟轮数，辅助空间为 O(mn)。

## 边界与验证

负一表示不再参与后续计算的格子。所有边界都为空时不必再进行下一轮。

本地通过 3 组公开输入和 45 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

深度优先搜索 · 广度优先搜索 · 数组 · 矩阵

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
