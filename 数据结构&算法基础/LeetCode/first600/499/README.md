# 499. 迷宫 III

困难 · 算法 · [原题](https://leetcode.cn/problems/the-maze-iii/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../498/README.md) · [下一题](../500/README.md)

球经过洞口立即落下，要求滚动距离最短，等距时指令串字典序最小。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0400-0499/0499.The%20Maze%20III/README.md)（CC BY-SA 4.0）核对题意和接口。方法签名依据公开资料整理，仍需与会员编辑器的当前模板核对。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](solution.py) | 会员题 · 仅本地 | — | — | — | — | — |
| [C++](solution.cpp) | 会员题 · 仅本地 | — | — | — | — | — |
| [Java](Solution.java) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 按距离与指令串双关键字搜索

沿每个方向模拟到墙前或洞口，优先队列先比较累计格数，再比较指令串。只保留每个位置最好的二元组。

### 为什么成立

每条有效边的距离为正，等距抵达同一位置的两条指令不会有一条是另一条的真前缀。续接相同后缀保持字典序，丢弃较差记录不会损失最优解。

时间复杂度为 `O(V(m+n+L log(V+1)))，V 为停点数，L 为最长候选指令串长度`，辅助空间为 `O(VL)`。

### 边界条件

洞可能位于走廊中部，模拟时要立即截断。取出过期堆项时跳过，最终不可达返回 impossible。

### Python 3

```python
from heapq import heappush, heappop


class Solution:
    def findShortestWay(self, maze, ball, hole):
        goal = tuple(hole)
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
                    if (x, y) == goal:
                        break
                if (x, y) != (r, c):
                    yield x, y, abs(x - r) + abs(y - c), letter

        dist = {tuple(ball): (0, "")}
        pq = [(0, "", *ball)]
        while pq:
            steps, path, r, c = heappop(pq)
            if (steps, path) != dist[r, c]:
                continue
            if (r, c) == goal:
                return path
            for x, y, delta, letter in moves(r, c):
                new = (steps + delta, path + letter)
                if (x, y) not in dist or new < dist[x, y]:
                    dist[x, y] = new
                    heappush(pq, (*new, x, y))
        return "impossible"
```

## C++ 与 Java 的实现细节

每个停点保留最短距离和该距离下字典序最小的路径。用两者共同排序的最小堆做 Dijkstra，滚动中一旦入洞就立即停止。V=mn，路径最大长度为 L，时间上界 O(V(m+n+L log V))，空间 O(V(L+1))。

### C++

```cpp
class Solution {
public:
    string findShortestWay(vector<vector<int>>& maze, vector<int>& ball, vector<int>& hole) {
        int m = maze.size(), n = maze[0].size(), source = ball[0] * n + ball[1],
            goal = hole[0] * n + hole[1];
        int dr[] = {1, 0, 0, -1}, dc[] = {0, -1, 1, 0};
        vector<int> dist(m * n, INT_MAX);
        vector<string> best(m * n);
        using State = tuple<int, string, int>;
        priority_queue<State, vector<State>, greater<State>> pq;
        dist[source] = 0;
        pq.emplace(0, "", source);
        while (!pq.empty()) {
            auto [d, path, id] = pq.top();
            pq.pop();
            if (dist[id] != d || best[id] != path) continue;
            if (id == goal) return path;
            for (int k = 0; k < 4; k++) {
                int r = id / n, c = id % n;
                while (r + dr[k] >= 0 && r + dr[k] < m && c + dc[k] >= 0 && c + dc[k] < n &&
                       maze[r + dr[k]][c + dc[k]] == 0) {
                    r += dr[k];
                    c += dc[k];
                    if (r * n + c == goal) break;
                }
                int v = r * n + c;
                if (v == id) continue;
                int nd = d + abs(r - id / n) + abs(c - id % n);
                if (nd > dist[v]) continue;
                string next = path + "dlru"[k];
                if (nd < dist[v] || next < best[v]) {
                    dist[v] = nd;
                    best[v] = next;
                    pq.emplace(nd, next, v);
                }
            }
        }
        return "impossible";
    }
};
```

### Java

```java
class Solution {
    public String findShortestWay(int[][] maze, int[] ball, int[] hole) {
        int m = maze.length, n = maze[0].length, source = ball[0] * n + ball[1],
            goal = hole[0] * n + hole[1];
        int[] dr = {1, 0, 0, -1}, dc = {0, -1, 1, 0}, dist = new int[m * n];
        Arrays.fill(dist, Integer.MAX_VALUE);
        String[] best = new String[m * n];
        record State(int d, String path, int id) {}
        PriorityQueue<State> pq =
            new PriorityQueue<>(Comparator.comparingInt(State::d).thenComparing(State::path));
        dist[source] = 0;
        best[source] = "";
        pq.add(new State(0, "", source));
        while (!pq.isEmpty()) {
            State top = pq.remove();
            int d = top.d(), id = top.id();
            String path = top.path();
            if (dist[id] != d || !path.equals(best[id])) continue;
            if (id == goal) return path;
            for (int k = 0; k < 4; k++) {
                int r = id / n, c = id % n;
                while (r + dr[k] >= 0 && r + dr[k] < m && c + dc[k] >= 0 && c + dc[k] < n
                    && maze[r + dr[k]][c + dc[k]] == 0) {
                    r += dr[k];
                    c += dc[k];
                    if (r * n + c == goal) break;
                }
                int v = r * n + c;
                if (v == id) continue;
                int nd = d + Math.abs(r - id / n) + Math.abs(c - id % n);
                if (nd > dist[v]) continue;
                String next = path + "dlru".charAt(k);
                if (nd < dist[v] || next.compareTo(best[v]) < 0) {
                    dist[v] = nd;
                    best[v] = next;
                    pq.add(new State(nd, next, v));
                }
            }
        }
        return "impossible";
    }
}
```

## 本地复核

Python 3 通过 130 项断言、C++ 通过 0 + 15 组、Java 通过 0 + 15 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
