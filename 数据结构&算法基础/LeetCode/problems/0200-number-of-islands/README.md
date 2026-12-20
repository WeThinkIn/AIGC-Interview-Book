# 200. 岛屿数量

[力扣中国站原题](https://leetcode.cn/problems/number-of-islands/) · 中等 · 图论 · [主实现](solution.py) · [对照实现](alternative.py) · [同类题](../../Hot100.md)

本次实测优先选用[主实现](solution.py)。时间和内存两项均不低于另一版，至少一项更高。[本题判题记录](https://leetcode.cn/problems/number-of-islands/submissions/764025858/)已核对 49/49 个用例。运行时间 226 ms，击败 **96.83%**，内存 21.1 MB，击败 99.21%。 [查看同语言对比](../../官方判题.md)

网格里的字符 `1` 表示陆地，`0` 表示海水。只允许沿上下左右移动，求连通陆地块数。主实现会改写输入。

## 发现陆地时立刻标记

按行扫描。遇到尚未访问的陆地，答案加一，再从它出发，把整个连通块清为海水。每个邻居在入栈时立刻改写，因此两个相邻节点不会反复把同一个格子推入栈。

对于两行 `10`、`01`，两个陆地格只在角点相接，答案是 2。若把右上角改成陆地，就出现一条横竖相连的路径，答案变为 1。

## 为什么成立

每次搜索沿四连通边扩展，不会越出当前岛屿。若同岛还有遗漏，取起点到遗漏格的一条路径，路径上首个遗漏格的前驱已经出栈，扩展时就应发现它，产生矛盾。因而每个岛屿恰好触发一次计数。

## Python 3 实现

完整实现可直接在对应题目的 Python 3 编辑器中使用。

```python
class Solution:
    def numIslands(self, grid: list[list[str]]) -> int:
        if not grid or not grid[0]:
            return 0
        rows, cols = len(grid), len(grid[0])
        islands = 0
        for row in range(rows):
            for col in range(cols):
                if grid[row][col] != '1':
                    continue
                islands += 1
                grid[row][col] = '0'
                stack = [(row, col)]
                while stack:
                    r, c = stack.pop()
                    if r > 0 and grid[r - 1][c] == '1':
                        grid[r - 1][c] = '0'
                        stack.append((r - 1, c))
                    if r + 1 < rows and grid[r + 1][c] == '1':
                        grid[r + 1][c] = '0'
                        stack.append((r + 1, c))
                    if c > 0 and grid[r][c - 1] == '1':
                        grid[r][c - 1] = '0'
                        stack.append((r, c - 1))
                    if c + 1 < cols and grid[r][c + 1] == '1':
                        grid[r][c + 1] = '0'
                        stack.append((r, c + 1))
        return islands
```

时间复杂度为 `O(mn)`，辅助空间为 `最坏 O(mn)`。

网格有 `m` 行、`n` 列，每格至多入栈一次，出栈时只查四个方向。借用输入省掉访问表，显式栈仍可能持有线性数量的格子。若调用方还要复用网格，可以增加一张字节访问表。

可对照[另一种写法](alternative.py)，用字节访问表保留原网格。 该版本的[官方记录](https://leetcode.cn/problems/number-of-islands/submissions/764026469/)显示运行时间击败 33.76%，内存击败 29.19%。

## 对照实现 · 保留原始网格

另建字节数组记录陆地是否已经发现。入栈前置位，同一位置不会被重复加入。网格可交给后续逻辑复用，代价是额外分配 mn 个标记位所在的字节。时间 O(mn)，最坏辅助空间 O(mn)。

```python
class Solution:
    def numIslands(self, grid: list[list[str]]) -> int:
        if not grid or not grid[0]:
            return 0
        rows, cols = len(grid), len(grid[0])
        seen = [bytearray(cols) for _ in grid]
        count = 0
        for i, row in enumerate(grid):
            for j, cell in enumerate(row):
                if cell != "1" or seen[i][j]:
                    continue
                count += 1
                stack = [(i, j)]
                seen[i][j] = 1
                while stack:
                    x, y = stack.pop()
                    for r, c in ((x-1, y), (x+1, y), (x, y-1), (x, y+1)):
                        if (0 <= r < rows and 0 <= c < cols and
                                not seen[r][c] and grid[r][c] == "1"):
                            seen[r][c] = 1
                            stack.append((r, c))
        return count
```

## 边界与验证

若将斜对角也当作邻居，棋盘格会被错误合并。测试用并查集对照全部 512 种 3×3 布局，并覆盖 300×300 的全陆地网格。

主实现已通过本地测试。力扣中国站官方通过。 [提交 764025858](https://leetcode.cn/problems/number-of-islands/submissions/764025858/) 的运行时间击败 96.83%，内存击败 99.21%。 [查看验证记录](verification.json)

[回到题解目录](../../README.md) · [两种实现的本地对比](../../本地对比.md) · [复习相关原理](../../../04_树堆图高频考点.md#q-012)
