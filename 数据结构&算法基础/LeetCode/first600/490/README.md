# 490. 迷宫

中等 · 算法 · [原题](https://leetcode.cn/problems/the-maze/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../489/README.md) · [下一题](../491/README.md)

判断球能否在目的格停下，每次选定方向后必须一直滚到墙边。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0400-0499/0490.The%20Maze/README.md)（CC BY-SA 4.0）核对题意和接口。方法签名依据公开资料整理，仍需与会员编辑器的当前模板核对。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](solution.py) | 会员题 · 仅本地 | — | — | — | — | — |
| [C++](solution.cpp) | 会员题 · 仅本地 | — | — | — | — | — |
| [Java](Solution.java) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 在停点图上广度优先搜索

队列只放允许重新选择方向的格子。每次沿四个方向找出撞墙前的最后一个空格，把未处理的停点入队。

### 为什么成立

任何合法轨迹都是停点图中的路径。每条搜索边也对应一次真实滚动，故可达性与队列能否取到目标等价。

时间复杂度为 `O(mn + V(m+n)) 上界，V 为可达停点数`，辅助空间为 `O(V)`。

### 边界条件

途中穿过目标不能算到达。原地撞墙不会形成新边，访问集合避免重复绕圈。

### Python 3

```python
from collections import deque


class Solution:
    def hasPath(self, maze, start, destination):
        m, n = len(maze), len(maze[0])

        def moves(r, c):
            for dr, dc, letter in (
                (1, 0, "d"),
                (0, -1, "l"),
                (0, 1, "r"),
                (-1, 0, "u"),
            ):
                x, y = r, c
                while 0 <= x + dr < m and 0 <= y + dc < n and maze[x + dr][y + dc] == 0:
                    x += dr
                    y += dc

                if (x, y) != (r, c):
                    yield x, y, abs(x - r) + abs(y - c), letter

        goal = tuple(destination)
        queue = deque([tuple(start)])
        seen = set(queue)
        while queue:
            p = queue.popleft()
            if p == goal:
                return True
            for x, y, _, _ in moves(*p):
                if (x, y) not in seen:
                    seen.add((x, y))
                    queue.append((x, y))
        return False
```

## C++ 与 Java 的实现细节

只有停稳的格子才是搜索状态，经过终点却不能停下不算到达。访问每个停点时向四个方向滚到障碍前。时间上界 O(mn(m+n))，空间 O(mn)。

### C++

```cpp
class Solution {
public:
    bool hasPath(vector<vector<int>>& maze, vector<int>& start, vector<int>& destination) {
        int m = maze.size(), n = maze[0].size(), head = 0, tail = 0;
        vector<int> q(m * n);
        vector<char> seen(m * n);
        int dr[] = {1, 0, 0, -1}, dc[] = {0, -1, 1, 0};
        q[tail++] = start[0] * n + start[1];
        seen[q[0]] = 1;
        while (head < tail) {
            int id = q[head++];
            if (id == destination[0] * n + destination[1]) return true;
            for (int k = 0; k < 4; k++) {
                int r = id / n, c = id % n;
                while (r + dr[k] >= 0 && r + dr[k] < m && c + dc[k] >= 0 && c + dc[k] < n &&
                       maze[r + dr[k]][c + dc[k]] == 0) {
                    r += dr[k];
                    c += dc[k];
                }
                int v = r * n + c;
                if (seen[v] == 0) {
                    seen[v] = 1;
                    q[tail++] = v;
                }
            }
        }
        return false;
    }
};
```

### Java

```java
class Solution {
    public boolean hasPath(int[][] maze, int[] start, int[] destination) {
        int m = maze.length, n = maze[0].length, head = 0, tail = 0;
        int[] q = new int[m * n], seen = new int[m * n];
        int dr[] = {1, 0, 0, -1}, dc[] = {0, -1, 1, 0};
        q[tail++] = start[0] * n + start[1];
        seen[q[0]] = 1;
        while (head < tail) {
            int id = q[head++];
            if (id == destination[0] * n + destination[1]) return true;
            for (int k = 0; k < 4; k++) {
                int r = id / n, c = id % n;
                while (r + dr[k] >= 0 && r + dr[k] < m && c + dc[k] >= 0 && c + dc[k] < n
                    && maze[r + dr[k]][c + dc[k]] == 0) {
                    r += dr[k];
                    c += dc[k];
                }
                int v = r * n + c;
                if (seen[v] == 0) {
                    seen[v] = 1;
                    q[tail++] = v;
                }
            }
        }
        return false;
    }
}
```

## 本地复核

Python 3 通过 130 项断言、C++ 通过 0 + 15 组、Java 通过 0 + 15 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
