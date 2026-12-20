# 505. 迷宫 II

中等 · 算法 · [原题](https://leetcode.cn/problems/the-maze-ii/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../504/README.md) · [下一题](../506/README.md)

求球恰好停在目标位置时经过的最少空格数。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0500-0599/0505.The%20Maze%20II/README.md)（CC BY-SA 4.0）核对题意和接口。方法签名依据公开资料整理，仍需与会员编辑器的当前模板核对。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](solution.py) | 会员题 · 仅本地 | — | — | — | — | — |
| [C++](solution.cpp) | 会员题 · 仅本地 | — | — | — | — | — |
| [Java](Solution.java) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 停点图上的 Dijkstra 算法

把停下后能选择新方向的位置当作顶点，用该次滚动经过的格数做边权，按累计距离从小到大扩展。

### 为什么成立

边权为正，取出当前最短且有效的堆项时，其距离已经确定。目标第一次以有效项出堆即得到全局最短距离。

时间复杂度为 `O(V(m+n+log(V+1)))，V 为可达停点数`，辅助空间为 `O(V)`。

### 边界条件

最少转弯次数不一定对应最短距离。目标若只能经过而无法停下，返回 −1。

### Python 3

```python
from heapq import heappush, heappop


class Solution:
    def shortestDistance(self, maze, start, destination):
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
        dist = {tuple(start): 0}
        pq = [(0, *start)]
        while pq:
            d, r, c = heappop(pq)
            if d != dist[r, c]:
                continue
            if (r, c) == goal:
                return d
            for x, y, w, _ in moves(r, c):
                if (x, y) not in dist or d + w < dist[x, y]:
                    dist[x, y] = d + w
                    heappush(pq, (d + w, x, y))
        return -1
```

## C++ 与 Java 的实现细节

将一次滚动视为连接两个停点的有权边，边权是实际滚动格数。按最短距离出堆时才能确定最优值，不能按滚动次数直接分层。时间上界 O(mn(m+n+log(mn)))，空间 O(mn)。

### C++

```cpp
class Solution {
public:
    int shortestDistance(vector<vector<int>>& maze, vector<int>& start, vector<int>& destination) {
        int m = maze.size(), n = maze[0].size(), source = start[0] * n + start[1],
            goal = destination[0] * n + destination[1];
        int dr[] = {1, 0, 0, -1}, dc[] = {0, -1, 1, 0};
        vector<int> dist(m * n, INT_MAX);
        using State = pair<int, int>;
        priority_queue<State, vector<State>, greater<State>> pq;
        dist[source] = 0;
        pq.emplace(0, source);
        while (!pq.empty()) {
            auto [d, id] = pq.top();
            pq.pop();
            if (d != dist[id]) continue;
            if (id == goal) return d;
            for (int k = 0; k < 4; k++) {
                int r = id / n, c = id % n;
                while (r + dr[k] >= 0 && r + dr[k] < m && c + dc[k] >= 0 && c + dc[k] < n &&
                       maze[r + dr[k]][c + dc[k]] == 0) {
                    r += dr[k];
                    c += dc[k];
                }
                int v = r * n + c;
                int nd = d + abs(r - id / n) + abs(c - id % n);
                if (nd < dist[v]) {
                    dist[v] = nd;
                    pq.emplace(nd, v);
                }
            }
        }
        return -1;
    }
};
```

### Java

```java
class Solution {
    public int shortestDistance(int[][] maze, int[] start, int[] destination) {
        int m = maze.length, n = maze[0].length, source = start[0] * n + start[1],
            goal = destination[0] * n + destination[1];
        int[] dr = {1, 0, 0, -1}, dc = {0, -1, 1, 0}, dist = new int[m * n];
        Arrays.fill(dist, Integer.MAX_VALUE);
        PriorityQueue<int[]> pq = new PriorityQueue<>((a, b) -> Integer.compare(a[0], b[0]));
        dist[source] = 0;
        pq.add(new int[] {0, source});
        while (!pq.isEmpty()) {
            int[] state = pq.remove();
            int d = state[0], id = state[1];
            if (d != dist[id]) continue;
            if (id == goal) return d;
            for (int k = 0; k < 4; k++) {
                int r = id / n, c = id % n;
                while (r + dr[k] >= 0 && r + dr[k] < m && c + dc[k] >= 0 && c + dc[k] < n
                    && maze[r + dr[k]][c + dc[k]] == 0) {
                    r += dr[k];
                    c += dc[k];
                }
                int v = r * n + c;
                int nd = d + Math.abs(r - id / n) + Math.abs(c - id % n);
                if (nd < dist[v]) {
                    dist[v] = nd;
                    pq.add(new int[] {nd, v});
                }
            }
        }
        return -1;
    }
}
```

## 本地复核

Python 3 通过 130 项断言、C++ 通过 0 + 15 组、Java 通过 0 + 15 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
