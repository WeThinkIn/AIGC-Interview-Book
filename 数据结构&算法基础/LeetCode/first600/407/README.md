# 407. 接雨水 II

困难 · 算法 · [原题](https://leetcode.cn/problems/trapping-rain-water-ii/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../406/README.md) · [下一题](../408/README.md)

求二维高度图在雨后能留住的总水量。

Python 3 推荐先看[对照解](alternative.py)。时间击败百分比更高，这一版的内存击败百分比较低。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/trapping-rain-water-ii/submissions/764048213/) | 42/42 | 113 ms | 60.78% | 21.3 MB | 49.57% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/trapping-rain-water-ii/submissions/764159717/) | 42/42 | 71 ms | 98.71% | 23.7 MB | 7.33% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 从最低边界向内扩展水位

把四周格子加入最小堆。每次取出当前最低的有效边界，邻格若低于它就计入高度差，再按地面与边界中的较高者加入堆。

### 为什么成立

格子的水位由通往边界的所有路径中，路径最高点的最小值决定。最小堆首先展开最低出口，其他未处理出口无法给相邻格提供更低的水位。

时间复杂度为 `O(mn log(mn))`，辅助空间为 `O(mn)`。

### 边界条件

每格入堆时标记，避免重复累加。没有内部格子的地图不会积水。

### Python 3 · 基础解

```python
from heapq import heapify, heappush, heappop


class Solution:
    def trapRainWater(self, heightMap):
        m, n = len(heightMap), len(heightMap[0])
        if min(m, n) < 3:
            return 0
        seen = [bytearray(n) for _ in range(m)]
        heap = []
        for i in range(m):
            for j in range(n) if i == 0 or i == m - 1 else (0, n - 1):
                heap.append((heightMap[i][j], i, j))
                seen[i][j] = 1
        heapify(heap)
        total = 0
        while heap:
            level, i, j = heappop(heap)
            for x, y in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)):
                if 0 <= x < m and 0 <= y < n and not seen[x][y]:
                    seen[x][y] = 1
                    ground = heightMap[x][y]
                    if ground < level:
                        total += level - ground
                    heappush(heap, (max(level, ground), x, y))
        return total
```

## 在当前水位下整片扩展低洼区

以边界作为初始最小堆。取出最低水位后，用普通队列扩展所有不高于当前水位的相邻格子，只有遇到更高地形才放回堆。

当前堆顶是通向边界的最低可用水位。所有沿不高于它的格子连通的位置都可按此水位流出，也无法通过更低的边界先被访问，因此能整片结算。

时间为 O(mn log(mn))，辅助空间为 O(mn)。只在四个方向扩展。行数或列数不足三时没有内部区域可以蓄水。

### Python 3 · 对照解

```python
from heapq import heappop, heappush, heapify


class Solution:
    def trapRainWater(self, heightMap):
        m, n = len(heightMap), len(heightMap[0])
        if min(m, n) < 3:
            return 0
        seen = [bytearray(n) for _ in heightMap]
        q = []
        for i, row in enumerate(heightMap):
            for j in range(n) if i in (0, m - 1) else (0, n - 1):
                seen[i][j] = 1
                q.append((row[j], i, j))
        heapify(q)
        total = 0
        while q:
            level, i, j = heappop(q)
            flood = [(i, j)]
            for a, b in flood:
                for x, y in ((a - 1, b), (a + 1, b), (a, b - 1), (a, b + 1)):
                    if 0 <= x < m and 0 <= y < n and not seen[x][y]:
                        seen[x][y] = 1
                        h = heightMap[x][y]
                        if h <= level:
                            total += level - h
                            flood.append((x, y))
                        else:
                            heappush(q, (h, x, y))
        return total
```

## C++ 与 Java 的实现细节

所有边界格作为初始排水口，最小堆每次确定最低的可达水位。首次接触新格子时，若地势更低，差值就是该格可存的水量。新边界高度取地势和原水位的较大者。时间 O(mn log(mn))，空间 O(mn)。

### C++

```cpp
class Solution {
public:
    int trapRainWater(vector<vector<int>>& heightMap) {
        int m = heightMap.size(), n = heightMap[0].size(), ans = 0;
        using Cell = array<int, 3>;
        priority_queue<Cell, vector<Cell>, greater<Cell>> q;
        vector<vector<char>> seen(m, vector<char>(n));
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++)
                if (!i || !j || i == m - 1 || j == n - 1) {
                    q.push({heightMap[i][j], i, j});
                    seen[i][j] = 1;
                }
        int d[] = {0, 1, 0, -1, 0};
        while (!q.empty()) {
            auto [h, r, c] = q.top();
            q.pop();
            for (int k = 0; k < 4; k++) {
                int i = r + d[k], j = c + d[k + 1];
                if (i < 0 || i >= m || j < 0 || j >= n || seen[i][j]) continue;
                seen[i][j] = 1;
                int x = heightMap[i][j];
                ans += max(0, h - x);
                q.push({max(x, h), i, j});
            }
        }
        return ans;
    }
};
```

### Java

```java
class Solution {
    public int trapRainWater(int[][] heightMap) {
        int m = heightMap.length, n = heightMap[0].length, ans = 0;
        PriorityQueue<int[]> q = new PriorityQueue<>((a, b) -> Integer.compare(a[0], b[0]));
        boolean[][] seen = new boolean[m][n];
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++)
                if (i == 0 || j == 0 || i == m - 1 || j == n - 1) {
                    q.add(new int[] {heightMap[i][j], i, j});
                    seen[i][j] = true;
                }
        int[] d = {0, 1, 0, -1, 0};
        while (!q.isEmpty()) {
            int[] p = q.remove();
            int h = p[0];
            for (int k = 0; k < 4; k++) {
                int i = p[1] + d[k], j = p[2] + d[k + 1];
                if (i < 0 || i >= m || j < 0 || j >= n || seen[i][j]) continue;
                seen[i][j] = true;
                int x = heightMap[i][j];
                ans += Math.max(0, h - x);
                q.add(new int[] {Math.max(x, h), i, j});
            }
        }
        return ans;
    }
}
```

## 本地复核

基础解 通过 2 + 65 组、对照解 通过 2 + 65 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
