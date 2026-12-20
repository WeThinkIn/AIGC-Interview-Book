# 994. 腐烂的橘子

Hot 100 · 第 52 题 · 图论

中等 · 算法 · [原题](https://leetcode.cn/problems/rotting-oranges/) · [Hot 100 目录](../README.md) · [验证记录](verification.json) · [上一题](../200/README.md) · [下一题](../207/README.md)

每分钟腐烂会传给上下左右相邻的新鲜橘子，求全部腐烂所需的最少时间，无法完成时返回 −1。

**数据范围与要求**　网格行列数均为 1 到 10。格子里的整数 0、1、2 分别表示空位、新鲜和腐烂。新腐烂的橘子要到下一分钟才能继续传染。

Python 3 本次推荐[对照解](variant.py)。与内存击败率最高的版本相比，时间击败率高 0.10 个百分点，内存击败率低 51.61 个百分点。官网显示的耗时均为 2 ms，此处按击败率区分。若优先内存，可看[基础解](main.py)。

C++ 本次推荐[第三解](extended.cpp)。与内存击败率最高的版本相比，时间击败率高 61.92 个百分点，内存击败率低 5.93 个百分点。若优先内存，可看[基础解](solution.cpp)。

Java 本次推荐[对照解](Alternative.java)。时间击败率并列最高，按内存击败率选出。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3 · 基础解](main.py) | [官网通过](https://leetcode.cn/problems/rotting-oranges/submissions/764029075/) | 307/307 | 2 ms | 80.41% | 19 MB | 85.42% |
| [Python 3 · 对照解](variant.py) | [官网通过](https://leetcode.cn/problems/rotting-oranges/submissions/764236751/) | 307/307 | 2 ms | 80.51% | 19.2 MB | 33.81% |
| [C++ · 基础解](solution.cpp) | [官网通过](https://leetcode.cn/problems/rotting-oranges/submissions/764186317/) | 307/307 | 1 ms | 38.08% | 16.1 MB | 99.19% |
| [C++ · 对照解](alternative.cpp) | [官网通过](https://leetcode.cn/problems/rotting-oranges/submissions/764236768/) | 307/307 | 0 ms | 100.00% | 16.4 MB | 66.76% |
| [C++ · 第三解](extended.cpp) | [官网通过](https://leetcode.cn/problems/rotting-oranges/submissions/764237583/) | 307/307 | 0 ms | 100.00% | 16.2 MB | 93.26% |
| [Java · 基础解](Solution.java) | [官网通过](https://leetcode.cn/problems/rotting-oranges/submissions/764186362/) | 307/307 | 1 ms | 100.00% | 43.4 MB | 61.64% |
| [Java · 对照解](Alternative.java) | [官网通过](https://leetcode.cn/problems/rotting-oranges/submissions/764236794/) | 307/307 | 1 ms | 100.00% | 43 MB | 99.71% |

</div>

## 把所有初始腐烂的橘子作为同一层起点

初始扫描时把所有腐烂位置同时入队，并统计新鲜橘子数。每分钟只处理这一轮开始时的队列长度，新感染位置入队前立即改写为腐烂状态。

### 手推一例

输入为 `grid = [[2,1,1],[1,1,1],[1,1,2]]`。

输出 `2`。

左上角和右下角同时扩散。第一分钟共有四个相邻格被感染，第二分钟触达另外两个角和中心。中心即使被多条路径触达，也只计一次。

### 为什么成立

多源广度优先搜索按到最近起点的距离递增。首次感染一个格子的轮次就是最早到达时间。新鲜数量首次为零的时刻自然对应最晚被感染的橘子。

时间复杂度为 `O(mn)`，辅助空间为 `O(mn)`。

### 边界条件

初始没有新鲜橘子时返回零。队列耗尽仍有新鲜橘子表示存在无法触达的区域。代码会修改网格。

### 如何选解法

所有初始腐烂的橘子在第 0 分钟同时开始扩散。逐个起点各跑一次搜索会反复经过相同格子。统一入队后，每个新鲜橘子第一次被发现的层数就是最早腐烂时间。分层时必须先固定当前队尾，避免刚变坏的橘子在同一分钟继续传播。

### Python 3 · 基础解

```python
from collections import deque


class Solution:
    def orangesRotting(self, grid):
        q = deque()
        fresh = minutes = 0
        rows, cols = len(grid), len(grid[0])
        for i, row in enumerate(grid):
            for j, value in enumerate(row):
                if value == 1:
                    fresh += 1
                elif value == 2:
                    q.append((i, j))
        while q and fresh:
            minutes += 1
            for _ in range(len(q)):
                i, j = q.popleft()
                for x, y in ((i + 1, j), (i - 1, j), (i, j - 1), (i, j + 1)):
                    if 0 <= x < rows and 0 <= y < cols and grid[x][y] == 1:
                        grid[x][y] = 2
                        fresh -= 1
                        q.append((x, y))
        return -1 if fresh else minutes
```

## Python 3 · 直接访问四邻格，逐层结算新增数量

保留行列坐标，展开四个方向的边界判断。被感染的格子在发现时立刻标记，下一分钟才会成为感染源。每轮结束时，新增格子数恰好等于减少的新鲜橘子数。时间 O(mn)，最坏辅助空间 O(mn)，会修改传入的网格。

### Python 3 · 对照解

```python
class Solution:
    def orangesRotting(self, grid):
        n = len(grid[0])
        rows = len(grid)
        fresh = 0
        front = []
        for i, row in enumerate(grid):
            for j, v in enumerate(row):
                if v == 1:
                    fresh += 1
                elif v == 2:
                    front.append((i, j))
        minutes = 0
        while fresh and front:
            more = []
            for r, c in front:
                if r and grid[r - 1][c] == 1:
                    grid[r - 1][c] = 2
                    more.append((r - 1, c))
                if r + 1 < rows and grid[r + 1][c] == 1:
                    grid[r + 1][c] = 2
                    more.append((r + 1, c))
                if c and grid[r][c - 1] == 1:
                    grid[r][c - 1] = 2
                    more.append((r, c - 1))
                if c + 1 < n and grid[r][c + 1] == 1:
                    grid[r][c + 1] = 2
                    more.append((r, c + 1))
            minutes += 1
            front = more
            fresh -= len(front)
        return -1 if fresh else minutes
```

## C++ 与 Java 的实现细节

遍历网格时把所有腐烂橘子一起入队，并记下新鲜橘子数量。每轮固定队尾位置，下一分钟才能处理新加入的格子，入队时立即把新鲜格改成腐烂，避免多个来源重复计数。若队列耗尽仍有新鲜橘子，说明它们不可达。时间和最坏辅助空间都是 O(mn)，会修改传入的网格。

### C++ · 基础解

```cpp
class Solution {
public:
    int orangesRotting(vector<vector<int>>& grid) {
        int m = grid.size(), n = grid[0].size(), fresh = 0;
        vector<int> queue;
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++) {
                if (grid[i][j] == 1)
                    ++fresh;
                else if (grid[i][j] == 2)
                    queue.push_back(i * n + j);
            }
        int minute = 0, dir[] = {-1, 0, 1, 0, -1};
        size_t at = 0;
        while (fresh && at < queue.size()) {
            ++minute;
            size_t end = queue.size();
            while (at < end) {
                int u = queue[at++];
                for (int k = 0; k < 4; k++) {
                    int x = u / n + dir[k], y = u % n + dir[k + 1];
                    if (x >= 0 && x < m && y >= 0 && y < n && grid[x][y] == 1) {
                        grid[x][y] = 2;
                        --fresh;
                        queue.push_back(x * n + y);
                    }
                }
            }
        }
        return fresh ? -1 : minute;
    }
};
```

## C++ · 直接访问四邻格，逐层结算新增数量

保留行列坐标，展开四个方向的边界判断。被感染的格子在发现时立刻标记，下一分钟才会成为感染源。每轮结束时，新增格子数恰好等于减少的新鲜橘子数。时间 O(mn)，最坏辅助空间 O(mn)，会修改传入的网格。

### C++ · 对照解

```cpp
class Solution {
public:
    int orangesRotting(vector<vector<int>>& grid) {
        int rows = grid.size(), cols = grid[0].size();
        vector<pair<int, int>> front, more;
        int fresh = 0, minute = 0;
        for (int i = 0; i < rows; ++i)
            for (int j = 0; j < cols; ++j) {
                if (grid[i][j] == 1) ++fresh;
                if (grid[i][j] == 2) front.emplace_back(i, j);
            }
        while (fresh && !front.empty()) {
            more.clear();
            auto push = [&](int i, int j) {
                if (grid[i][j] == 1) {
                    grid[i][j] = 2;
                    more.emplace_back(i, j);
                    --fresh;
                }
            };
            for (auto [i, j] : front) {
                if (i) push(i - 1, j);
                if (i + 1 < rows) push(i + 1, j);
                if (j) push(i, j - 1);
                if (j + 1 < cols) push(i, j + 1);
            }
            ++minute;
            front.swap(more);
        }
        return fresh ? -1 : minute;
    }
};
```

## C++ · 给网格补一圈空格，用定长队列逐层扩散

题面限定网格最多 10 行 10 列。把原网格放进带边框的 12×12 数组，一维下标加减 1 或 12 就能得到四邻居，越界位置只会碰到空格。队列用一个字节记录下标，每层开始时固定尾位置。本轮首次遇到新鲜橘子就把它标为已处理并入队，下一层才能继续传播。每个橘子最多入队一次，队列长度不超过 100。时间 O(mn)，按网格规模计辅助空间 O(mn)，本题上界下数组大小固定。输入网格保持原样。

### C++ · 第三解

```cpp
class Solution {
public:
    int orangesRotting(vector<vector<int>>& grid) {
        unsigned char cells[144]{}, pending[100];
        int head = 0, tail = 0, fresh = 0;
        for (int r = 0; r < grid.size(); r++)
            for (int c = 0; c < grid[r].size(); c++) {
                int id = (r + 1) * 12 + c + 1;
                if (grid[r][c] == 1) {
                    cells[id] = 1;
                    ++fresh;
                } else if (grid[r][c] == 2) {
                    pending[tail++] = id;
                }
            }
        int minutes = 0;
        while (head < tail && fresh) {
            int end = tail;
            ++minutes;
            while (head < end) {
                int i = pending[head++];
                for (int j : {i - 1, i + 1, i - 12, i + 12}) {
                    if (!cells[j]) continue;
                    cells[j] = 0;
                    --fresh;
                    pending[tail++] = j;
                }
            }
        }
        return fresh ? -1 : minutes;
    }
};
```

## Java 实现

### Java · 基础解

```java
class Solution {
    public int orangesRotting(int[][] grid) {
        int m = grid.length, n = grid[0].length;
        int[] queue = new int[m * n], dir = {-1, 0, 1, 0, -1};
        int fresh = 0, front = 0, back = 0, minute = 0;
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++) {
                if (grid[i][j] == 1) fresh++;
                if (grid[i][j] == 2) queue[back++] = i * n + j;
            }
        while (front < back && fresh > 0) {
            minute++;
            int end = back;
            while (front < end) {
                int u = queue[front++];
                for (int k = 0; k < 4; k++) {
                    int x = u / n + dir[k], y = u % n + dir[k + 1];
                    if (x >= 0 && x < m && y >= 0 && y < n && grid[x][y] == 1) {
                        grid[x][y] = 2;
                        fresh--;
                        queue[back++] = x * n + y;
                    }
                }
            }
        }
        return fresh == 0 ? minute : -1;
    }
}
```

## Java · 直接访问四邻格，逐层结算新增数量

保留行列坐标，展开四个方向的边界判断。被感染的格子在发现时立刻标记，下一分钟才会成为感染源。每轮结束时，新增格子数恰好等于减少的新鲜橘子数。时间 O(mn)，最坏辅助空间 O(mn)，会修改传入的网格。

### Java · 对照解

```java
class Solution {
    public int orangesRotting(int[][] grid) {
        int m = grid.length, n = grid[0].length, fresh = 0, time = 0;
        int[] qr = new int[m * n], qc = new int[m * n];
        int size = 0, start = 0;
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++) {
                if (grid[i][j] == 2) {
                    qr[size] = i;
                    qc[size++] = j;
                } else if (grid[i][j] == 1)
                    fresh++;
            }
        while (fresh > 0 && start < size) {
            int end = size;
            while (start < end) {
                int x = qr[start], y = qc[start++];
                if (x > 0 && grid[x - 1][y] == 1) {
                    grid[x - 1][y] = 2;
                    qr[size] = x - 1;
                    qc[size++] = y;
                }
                if (x + 1 < m && grid[x + 1][y] == 1) {
                    grid[x + 1][y] = 2;
                    qr[size] = x + 1;
                    qc[size++] = y;
                }
                if (y > 0 && grid[x][y - 1] == 1) {
                    grid[x][y - 1] = 2;
                    qr[size] = x;
                    qc[size++] = y - 1;
                }
                if (y + 1 < n && grid[x][y + 1] == 1) {
                    grid[x][y + 1] = 2;
                    qr[size] = x;
                    qc[size++] = y + 1;
                }
            }
            time++;
            fresh -= size - end;
        }
        return fresh == 0 ? time : -1;
    }
}
```

## 本地复核

Python 3 · 基础解 通过 3 + 45 组、Python 3 · 对照解 通过 3 + 45 组、C++ · 基础解 通过 3 + 9 组、C++ · 对照解 通过 3 + 9 组、C++ · 第三解 通过 3 + 9 组、Java · 基础解 通过 3 + 9 组、Java · 对照解 通过 3 + 9 组。

另用[手推例子](../examples.json)和边界输入逐版复核，这些检查单独统计。

本题另有 21,297 组输入用于[专项测试](../check_small.py)。在 Hot 100 目录运行 `python3 -B check_small.py --only 994` 可复测本题所有版本。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
