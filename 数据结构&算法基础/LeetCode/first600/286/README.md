# 286. 墙与门

中等 · 算法 · [原题](https://leetcode.cn/problems/walls-and-gates/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../285/README.md) · [下一题](../287/README.md)

网格中有墙、门和空房间，把每间空房到最近门的距离写回原网格。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0200-0299/0286.Walls%20and%20Gates/README.md)（CC BY-SA 4.0）核对题意和接口。方法签名依据公开资料整理，仍需与会员编辑器的当前模板核对。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](solution.py) | 会员题 · 仅本地 | — | — | — | — | — |
| [C++](solution.cpp) | 会员题 · 仅本地 | — | — | — | — | — |
| [Java](Solution.java) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 以全部门为起点同步扩散距离

所有门以距离零同时入队。弹出一格时，只给仍处于无穷大状态的相邻空房赋值，再将其入队。

### 为什么成立

广度优先搜索按步数递增处理。每个空房第一次被任一门的搜索触及时，得到的就是所有门中的最短距离。

时间复杂度为 `O(mn)`，辅助空间为 `O(mn)`。

### 边界条件

墙和门都不改写。被完全隔开的房间保留初始无穷大。

### Python 3

```python
from collections import deque


class Solution:
    def wallsAndGates(self, rooms):
        if not rooms:
            return
        m, n = len(rooms), len(rooms[0])
        q = deque(
            (i, j) for i, row in enumerate(rooms) for j, x in enumerate(row) if x == 0
        )
        while q:
            i, j = q.popleft()
            for a, b in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)):
                if 0 <= a < m and 0 <= b < n and rooms[a][b] == 2147483647:
                    rooms[a][b] = rooms[i][j] + 1
                    q.append((a, b))
```

## C++ 与 Java 的实现细节

所有门同时作为距离零的起点。第一次访问空房间就写入最近距离并加入队列，墙和已访问位置都跳过。时间和队列空间上界 O(mn)，原地更新房间矩阵。

### C++

```cpp
class Solution {
public:
    void wallsAndGates(vector<vector<int>>& rooms) {
        int m = rooms.size();
        if (m == 0) return;
        int n = rooms[0].size(), head = 0, tail = 0;
        vector<int> q(m * n);
        int d[] = {-1, 0, 1, 0, -1};
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++)
                if (rooms[i][j] == 0) q[tail++] = i * n + j;
        while (head < tail) {
            int p = q[head++], r = p / n, c = p % n;
            for (int k = 0; k < 4; k++) {
                int i = r + d[k], j = c + d[k + 1];
                if (i >= 0 && i < m && j >= 0 && j < n && rooms[i][j] == INT_MAX) {
                    rooms[i][j] = rooms[r][c] + 1;
                    q[tail++] = i * n + j;
                }
            }
        }
    }
};
```

### Java

```java
class Solution {
    public void wallsAndGates(int[][] rooms) {
        int m = rooms.length;
        if (m == 0) return;
        int n = rooms[0].length, head = 0, tail = 0;
        int[] q = new int[m * n];
        int d[] = {-1, 0, 1, 0, -1};
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++)
                if (rooms[i][j] == 0) q[tail++] = i * n + j;
        while (head < tail) {
            int p = q[head++], r = p / n, c = p % n;
            for (int k = 0; k < 4; k++) {
                int i = r + d[k], j = c + d[k + 1];
                if (i >= 0 && i < m && j >= 0 && j < n && rooms[i][j] == Integer.MAX_VALUE) {
                    rooms[i][j] = rooms[r][c] + 1;
                    q[tail++] = i * n + j;
                }
            }
        }
    }
}
```

## 本地复核

Python 3 通过 2 项断言、C++ 通过 0 + 2 组、Java 通过 0 + 2 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
