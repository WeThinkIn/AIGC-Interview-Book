# 200. 岛屿数量

Hot 100 · 第 51 题 · 图论

中等 · 算法 · [原题](https://leetcode.cn/problems/number-of-islands/) · [Hot 100 目录](../README.md) · [验证记录](verification.json) · [上一题](../124/README.md) · [下一题](../994/README.md)

网格中字符 1 表示陆地，0 表示海水。求岛屿总数。基础解会改写输入。

**数据范围与要求**　网格的行数、列数各为 1 到 300。每个格子是字符 0 或 1。相邻陆地只按上下左右连接，对角接触要分开计数。

Python 3 本次推荐[基础解](main.py)。时间击败率最高，内存击败率也不低于其他版本。

C++ 本次推荐[对照解](alternative.cpp)。与内存击败率最高的版本相比，时间击败率高 6.34 个百分点，内存击败率低 6.54 个百分点。若优先内存，可看[基础解](solution.cpp)。

Java 本次推荐[对照解](Alternative.java)。时间击败率最高，内存击败率也不低于其他版本。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3 · 基础解](main.py) | [官网通过](https://leetcode.cn/problems/number-of-islands/submissions/764025858/) | 49/49 | 226 ms | 96.83% | 21.1 MB | 99.21% |
| [Python 3 · 对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/number-of-islands/submissions/764026469/) | 49/49 | 252 ms | 33.76% | 21.4 MB | 29.19% |
| [C++ · 基础解](solution.cpp) | [官网通过](https://leetcode.cn/problems/number-of-islands/submissions/764166022/) | 49/49 | 26 ms | 81.28% | 15.6 MB | 99.79% |
| [C++ · 对照解](alternative.cpp) | [官网通过](https://leetcode.cn/problems/number-of-islands/submissions/764228294/) | 49/49 | 25 ms | 87.61% | 15.8 MB | 93.25% |
| [C++ · 第三解](extended.cpp) | [官网通过](https://leetcode.cn/problems/number-of-islands/submissions/764237563/) | 49/49 | 27 ms | 72.68% | 15.6 MB | 99.77% |
| [Java · 基础解](Solution.java) | [官网通过](https://leetcode.cn/problems/number-of-islands/submissions/764166075/) | 49/49 | 4 ms | 32.09% | 50.9 MB | 85.37% |
| [Java · 对照解](Alternative.java) | [官网通过](https://leetcode.cn/problems/number-of-islands/submissions/764186800/) | 49/49 | 3 ms | 96.02% | 50.8 MB | 87.27% |

</div>

## 发现陆地时立刻标记

按行扫描。遇到尚未访问的陆地，答案加一，再从它出发，把整个连通块清为海水。每个邻居在入栈时立刻改写，因此两个相邻节点不会反复把同一个格子推入栈。

对于两行 10、01，两个陆地格只在角点相接，答案是 2。若把右上角改成陆地，就出现一条横竖相连的路径，答案变为 1。

### 手推一例

输入为 `grid = [["1","1","0"],["0","0","1"],["1","0","1"]]`。

输出 `3`。

左上角两个 1 组成第一座岛。右边竖直相邻的两个 1 组成第二座，左下角的 1 单独成岛。对角线接触不构成连接。

### 为什么成立

每次搜索沿四连通边扩展，不会越出当前岛屿。若同岛还有遗漏，取起点到遗漏格的一条路径，路径上首个遗漏格的前驱已经出栈，扩展时就应发现它，产生矛盾。因而每个岛屿恰好触发一次计数。

时间复杂度为 `O(mn)`，辅助空间为 `最坏 O(mn)`。

网格有 m 行、n 列，每格至多入栈一次，出栈时只查四个方向。借用输入省掉访问表，显式栈仍可能持有线性数量的格子。若调用方还要复用网格，可以增加一张字节访问表。

### 边界条件

若将斜对角也当作邻居，棋盘格会被错误合并。测试用并查集对照全部 512 种 3×3 布局，并覆盖 300×300 的全陆地网格。

### 如何选解法

允许改写网格时，可以在发现陆地时就把它标为已处理。若进一步用格子保存回退方向，连深度优先搜索的路径栈也能省下。连续陆地很多时，一次处理同一行的相连段能减少重复扩展。若输入还有其他读者，可以另建访问表。斜对角相邻的两块陆地不能直接相连。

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

### C++ · 基础解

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

## C++ · 从一格扩展到整段相连的陆地

入栈的坐标只作为陆地段的种子。从该位置向左找到连续段的开头，再向右一次标记整段，并尝试把上下邻居加入待处理栈。每个格子只会实际标记一次，重复种子在弹出时直接跳过。时间 O(mn)，最坏辅助空间 O(mn)，会改变网格。

### C++ · 对照解

```cpp
class Solution {
public:
    int numIslands(vector<vector<char>>& grid) {
        int m = grid.size(), n = grid[0].size(), total = 0;
        vector<pair<int, int>> seeds;
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++) {
                if (grid[i][j] != '1') continue;
                ++total;
                seeds.emplace_back(i, j);
                while (!seeds.empty()) {
                    auto [r, c] = seeds.back();
                    seeds.pop_back();
                    auto& row = grid[r];
                    if (row[c] != '1') continue;
                    while (c > 0 && row[c - 1] == '1')
                        --c;
                    while (c < n && row[c] == '1') {
                        row[c] = '0';
                        if (r > 0 && grid[r - 1][c] == '1') seeds.emplace_back(r - 1, c);
                        if (r + 1 < m && grid[r + 1][c] == '1') seeds.emplace_back(r + 1, c);
                        ++c;
                    }
                }
            }
        return total;
    }
};
```

## C++ · 在访问过的陆地上写回退方向

从一块尚未访问的陆地开始深度优先搜索。向相邻陆地前进一步，就在新位置写下回到父位置的方向。走到没有新邻居的位置时，读出方向，把当前位置改为水，再顺着方向返回。起点单独标记，到起点且周围没有未访问陆地时，整座岛都已经走完。每块陆地只进入一次、退出一次，每步最多看四个邻居，时间 O(mn)，辅助空间 O(1)。最终所有陆地均改为水，只适用于可以覆盖原网格的场合。

### C++ · 第三解

```cpp
class Solution {
public:
    int numIslands(vector<vector<char>>& grid) {
        int rows = grid.size(), cols = grid[0].size(), count = 0;
        for (int i = 0; i < rows; i++) {
            for (int j = 0; j < cols; j++) {
                if (grid[i][j] != '1') continue;
                ++count;
                int r = i, c = j;
                grid[r][c] = 'S';
                while (true) {
                    if (c + 1 < cols && grid[r][c + 1] == '1')
                        grid[r][++c] = 'L';
                    else if (r + 1 < rows && grid[r + 1][c] == '1')
                        grid[++r][c] = 'U';
                    else if (c > 0 && grid[r][c - 1] == '1')
                        grid[r][--c] = 'R';
                    else if (r > 0 && grid[r - 1][c] == '1')
                        grid[--r][c] = 'D';
                    else {
                        char back = grid[r][c];
                        grid[r][c] = '0';
                        if (back == 'S') break;
                        if (back == 'L')
                            --c;
                        else if (back == 'U')
                            --r;
                        else if (back == 'R')
                            ++c;
                        else
                            ++r;
                    }
                }
            }
        }
        return count;
    }
};
```

## Java 实现

### Java · 基础解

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

## Java · 把一整段横向陆地作为一次扩展

每次从种子格向左、向右展开，把连续陆地一次置零，并向上、下两行加入尚未处理的邻居。重复入栈的种子出栈时跳过。每个格只会被真正清除一次，且最多向相邻两行各压入一次。时间 O(mn)，栈空间 O(mn)，会修改网格。大块陆地中减少了除法和取余操作。

### Java · 对照解

```java
class Solution {
    public int numIslands(char[][] grid) {
        int m = grid.length, n = grid[0].length, answer = 0;
        int[] work = new int[2 * m * n + 1];
        for (int r = 0; r < m; r++) {
            for (int c = 0; c < n; c++) {
                if (grid[r][c] != '1') continue;
                answer++;
                int top = 0;
                work[top++] = r * n + c;
                while (top > 0) {
                    int key = work[--top], row = key / n, col = key % n;
                    char[] line = grid[row];
                    if (line[col] != '1') continue;
                    while (col > 0 && line[col - 1] == '1')
                        col--;
                    for (; col < n && line[col] == '1'; ++col) {
                        line[col] = '0';
                        if (row > 0 && grid[row - 1][col] == '1') work[top++] = (row - 1) * n + col;
                        if (row + 1 < m && grid[row + 1][col] == '1')
                            work[top++] = (row + 1) * n + col;
                    }
                }
            }
        }
        return answer;
    }
}
```

## 本地复核

Python 3 · 基础解 通过 2 + 45 组、Python 3 · 对照解 通过 2 + 45 组、C++ · 基础解 通过 2 + 9 组、C++ · 对照解 通过 2 + 9 组、C++ · 第三解 通过 2 + 9 组、Java · 基础解 通过 2 + 9 组、Java · 对照解 通过 2 + 9 组。

另用[手推例子](../examples.json)和边界输入逐版复核，这些检查单独统计。

本题另有 74,954 组输入用于[专项测试](../check_small.py)。在 Hot 100 目录运行 `python3 -B check_small.py --only 200` 可复测本题所有版本。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
