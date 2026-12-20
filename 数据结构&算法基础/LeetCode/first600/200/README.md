# 200. 岛屿数量

中等 · 算法 · [原题](https://leetcode.cn/problems/number-of-islands/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../199/README.md) · [下一题](../201/README.md)

网格里的字符 1 表示陆地，0 表示海水。只允许沿上下左右移动，求连通陆地块数。主实现会改写输入。

Python 3 推荐先看[基础解](main.py)。时间和内存两项均不低于另一版，至少一项更高。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/number-of-islands/submissions/764025858/) | 49/49 | 226 ms | 96.83% | 21.1 MB | 99.21% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/number-of-islands/submissions/764026469/) | 49/49 | 252 ms | 33.76% | 21.4 MB | 29.19% |
| [C++](solution.cpp) | [官网通过](https://leetcode.cn/problems/number-of-islands/submissions/764166022/) | 49/49 | 26 ms | 81.28% | 15.6 MB | 99.79% |
| [Java](Solution.java) | [官网通过](https://leetcode.cn/problems/number-of-islands/submissions/764166075/) | 49/49 | 4 ms | 32.09% | 50.9 MB | 85.37% |

</div>

## 发现陆地时立刻标记

按行扫描。遇到尚未访问的陆地，答案加一，再从它出发，把整个连通块清为海水。每个邻居在入栈时立刻改写，因此两个相邻节点不会反复把同一个格子推入栈。

对于两行 10、01，两个陆地格只在角点相接，答案是 2。若把右上角改成陆地，就出现一条横竖相连的路径，答案变为 1。

### 为什么成立

每次搜索沿四连通边扩展，不会越出当前岛屿。若同岛还有遗漏，取起点到遗漏格的一条路径，路径上首个遗漏格的前驱已经出栈，扩展时就应发现它，产生矛盾。因而每个岛屿恰好触发一次计数。

时间复杂度为 `O(mn)`，辅助空间为 `最坏 O(mn)`。

网格有 m 行、n 列，每格至多入栈一次，出栈时只查四个方向。借用输入省掉访问表，显式栈仍可能持有线性数量的格子。若调用方还要复用网格，可以增加一张字节访问表。

### 边界条件

若将斜对角也当作邻居，棋盘格会被错误合并。测试用并查集对照全部 512 种 3×3 布局，并覆盖 300×300 的全陆地网格。

### Python 3 · 基础解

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

## 保留原始网格

另建字节数组记录陆地是否已经发现。入栈前置位，同一位置不会被重复加入。网格可交给后续逻辑复用，代价是额外分配 mn 个标记位所在的字节。时间 O(mn)，最坏辅助空间 O(mn)。

### Python 3 · 对照解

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

## C++ 与 Java 的实现细节

用一维下标表示待遍历格子，发现陆地时立刻在输入网格上改为水，保证每格只入栈一次。显式栈避免长条岛屿造成递归溢出。时间与最坏辅助空间均为 O(mn)。

### C++

```cpp
class Solution {
public:
    int numIslands(vector<vector<char>>& grid) {
        int m = grid.size(), n = grid[0].size(), count = 0;
        vector<int> pending;
        int dir[] = {-1, 0, 1, 0, -1};
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++) {
                if (grid[i][j] != '1') continue;
                ++count;
                grid[i][j] = '0';
                pending.push_back(i * n + j);
                while (!pending.empty()) {
                    int p = pending.back();
                    pending.pop_back();
                    for (int k = 0; k < 4; k++) {
                        int r = p / n + dir[k], c = p % n + dir[k + 1];
                        if (r >= 0 && r < m && c >= 0 && c < n && grid[r][c] == '1') {
                            grid[r][c] = '0';
                            pending.push_back(r * n + c);
                        }
                    }
                }
            }
        return count;
    }
};
```

### Java

```java
class Solution {
    public int numIslands(char[][] grid) {
        int m = grid.length, n = grid[0].length, count = 0;
        int[] work = new int[m * n], dir = {-1, 0, 1, 0, -1};
        int top = 0;
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++) {
                if (grid[i][j] != '1')
                    continue;
                count++;
                grid[i][j] = '0';
                work[top++] = i * n + j;
                while (top > 0) {
                    int p = work[--top];
                    for (int k = 0; k < 4; k++) {
                        int r = p / n + dir[k], c = p % n + dir[k + 1];
                        if (r >= 0 && r < m && c >= 0 && c < n && grid[r][c] == '1') {
                            grid[r][c] = '0';
                            work[top++] = r * n + c;
                        }
                    }
                }
            }
        return count;
    }
}
```

## 本地复核

基础解 通过 2 + 45 组、对照解 通过 2 + 45 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
