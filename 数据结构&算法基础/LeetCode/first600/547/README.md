# 547. 省份数量

中等 · 算法 · [原题](https://leetcode.cn/problems/number-of-provinces/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../546/README.md) · [下一题](../548/README.md)

根据城市直接连接矩阵求省份个数。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/number-of-provinces/submissions/764054534/) | 114/114 | 4 ms | 76.73% | 20.1 MB | 71.08% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 从未访问城市出发标记整个连通分量

遍历每个城市，遇到未访问城市便启动深度优先遍历，根据矩阵对应行找出所有相邻城市。

### 为什么成立

一次遍历恰好得到与该起点直接或间接相连的全部城市。每次新启动遍历就对应一个尚未统计的省份。

时间复杂度为 `O(n²)`，辅助空间为 `O(n)`。

### 边界条件

对角线为一，入栈前完成标记可以避免重复处理自身。矩阵的每一行只访问一次。

### Python 3

```python
class Solution:
    def findCircleNum(self, isConnected):
        visited = bytearray(len(isConnected))
        total = 0
        for i in range(len(visited)):
            if visited[i]:
                continue
            total += 1
            visited[i] = 1
            stack = [i]
            while stack:
                u = stack.pop()
                for v, edge in enumerate(isConnected[u]):
                    if edge and not visited[v]:
                        visited[v] = 1
                        stack.append(v)
        return total
```

## C++ 与 Java 的实现细节

每从一座未访问城市开始广度优先搜索，就能遍历整个连通分量。每座城市入队一次，出队时扫描一行邻接矩阵。时间 O(n²)，额外空间 O(n)。

### C++

```cpp
class Solution {
public:
    int findCircleNum(vector<vector<int>>& isConnected) {
        int n = isConnected.size(), count = 0;
        vector<int> q(n);
        vector<char> seen(n);
        for (int i = 0; i < n; i++) {
            if (seen[i] != 0) continue;
            seen[i] = 1;
            count++;
            int head = 0, tail = 0;
            q[tail++] = i;
            while (head < tail) {
                int p = q[head++];
                for (int j = 0; j < n; j++)
                    if (seen[j] == 0 && isConnected[p][j] == 1) {
                        seen[j] = 1;
                        q[tail++] = j;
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
    public int findCircleNum(int[][] isConnected) {
        int n = isConnected.length, count = 0;
        int[] q = new int[n], seen = new int[n];
        for (int i = 0; i < n; i++) {
            if (seen[i] != 0) continue;
            seen[i] = 1;
            count++;
            int head = 0, tail = 0;
            q[tail++] = i;
            while (head < tail) {
                int p = q[head++];
                for (int j = 0; j < n; j++)
                    if (seen[j] == 0 && isConnected[p][j] == 1) {
                        seen[j] = 1;
                        q[tail++] = j;
                    }
            }
        }
        return count;
    }
}
```

## 本地复核

Python 3 通过 2 + 85 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
