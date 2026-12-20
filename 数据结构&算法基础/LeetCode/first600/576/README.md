# 576. 出界的路径数

中等 · 算法 · [原题](https://leetcode.cn/problems/out-of-boundary-paths/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../575/README.md) · [下一题](../577/README.md)

统计在最多 K 步内首次走出网格的路径数。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/out-of-boundary-paths/submissions/764148441/) | 94/94 | 35 ms | 91.67% | 27.1 MB | 32.29% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 按坐标和剩余步数记忆化

从当前位置枚举下一步的四个方向，缓存相同坐标和剩余步数的结果。剩余步数连最近边界外都到不了时直接返回零。

### 为什么成立

任一路径有唯一的第一步，各方向的方案可以相加。第一次越界就结束计数，越界后的不同走法不会再被重复计算。

时间复杂度为 `O(mnK)，K 为允许步数`，辅助空间为 `O(mnK)`。

### 边界条件

先判断越界再判断步数，恰好耗尽最后一步出界仍要计入。

### Python 3

```python
from functools import cache


class Solution:
    def findPaths(self, m, n, maxMove, startRow, startColumn):
        mod = 10**9 + 7

        @cache
        def paths(x, y, left):
            if x < 0 or x >= m or y < 0 or y >= n:
                return 1
            if left <= min(x, m - 1 - x, y, n - 1 - y):
                return 0
            rest = left - 1
            return (
                paths(x + 1, y, rest)
                + paths(x - 1, y, rest)
                + paths(x, y + 1, rest)
                + paths(x, y - 1, rest)
            ) % mod

        return paths(startRow, startColumn, maxMove)
```

## C++ 与 Java 的实现细节

把每个格子的答案定义为剩余步数内能出界的路径数。向边界外走一步直接贡献一条，其余方向读取上一轮相邻格子的值。用两层数组交替计算，时间 O(mn·maxMove)，空间 O(mn)。

### C++

```cpp
class Solution {
public:
    int findPaths(int m, int n, int maxMove, int startRow, int startColumn) {
        vector<int> a(m * n), b(m * n);
        int mod = 1000000007;
        for (int step = 0; step < maxMove; step++) {
            for (int r = 0; r < m; r++)
                for (int c = 0; c < n; c++) {
                    int p = r * n + c;
                    long long ways = (r == 0 ? 1 : a[p - n]) + (r == m - 1 ? 1 : a[p + n]);
                    ways += (c == 0 ? 1 : a[p - 1]) + (c == n - 1 ? 1 : a[p + 1]);
                    b[p] = (int)(ways % mod);
                }
            a.swap(b);
        }
        return a[startRow * n + startColumn];
    }
};
```

### Java

```java
class Solution {
    public int findPaths(int m, int n, int maxMove, int startRow, int startColumn) {
        int[] a = new int[m * n], b = new int[m * n];
        int mod = 1000000007;
        for (int step = 0; step < maxMove; step++) {
            for (int r = 0; r < m; r++)
                for (int c = 0; c < n; c++) {
                    int p = r * n + c;
                    long ways = (r == 0 ? 1 : a[p - n]) + (r == m - 1 ? 1 : a[p + n]);
                    ways += (c == 0 ? 1 : a[p - 1]) + (c == n - 1 ? 1 : a[p + 1]);
                    b[p] = (int) (ways % mod);
                }
            int[] t = a;
            a = b;
            b = t;
        }
        return a[startRow * n + startColumn];
    }
}
```

## 本地复核

Python 3 通过 2 + 50 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
