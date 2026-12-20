# 593. 有效的正方形

中等 · 算法 · [原题](https://leetcode.cn/problems/valid-square/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../592/README.md) · [下一题](../594/README.md)

判断无序给出的四个平面点能否形成非退化正方形。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/valid-square/submissions/764148951/) | 257/257 | 0 ms | 100.00% | 19.3 MB | 25.88% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 检查四条等边与两条对角线的平方长度

计算六个点对的距离平方并排序，要求四条短边相等且非零，两个长距离均为短距离平方值的两倍。

### 为什么成立

若两条长线共享端点，其余三点之间就必须全是短线，形成非退化等边三角形。整数坐标三角形的面积是半整数，而边长平方为正整数的等边三角形面积是无理数，故不可能。两条长线因此连接不同点对。固定一条对角线后，另两点只能是以两端为圆心、边长为半径的两个圆的交点，恰好构成正方形。

时间复杂度为 `O(1)`，辅助空间为 `O(1)`。

### 边界条件

距离平方保留大小关系且避免浮点误差，先排除零边长才能拒绝重合点。

### Python 3

```python
from itertools import combinations


class Solution:
    def validSquare(self, p1, p2, p3, p4):
        dist = sorted(
            (a - c) ** 2 + (b - d) ** 2
            for (a, b), (c, d) in combinations((p1, p2, p3, p4), 2)
        )
        return 0 < dist[0] == dist[3] and dist[4] == dist[5] == 2 * dist[0]
```

## C++ 与 Java 的实现细节

四点确定六个距离平方。排序后检查四条非零等长边、两条等长对角线，以及对角线平方为边长平方的两倍。点数固定，时间和空间都是 O(1)。

### C++

```cpp
class Solution {
public:
    bool validSquare(vector<int>& p1, vector<int>& p2, vector<int>& p3, vector<int>& p4) {
        vector<vector<int>> p = {p1, p2, p3, p4};
        int d[6];
        int k = 0;
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < i; j++) {
                int x = p[i][0] - p[j][0], y = p[i][1] - p[j][1];
                d[k++] = x * x + y * y;
            }
        sort(d, d + 6);
        return d[0] > 0 && d[0] == d[1] && d[1] == d[2] && d[2] == d[3] && d[4] == d[5] &&
               d[4] == 2 * d[0];
    }
};
```

### Java

```java
class Solution {
    public boolean validSquare(int[] p1, int[] p2, int[] p3, int[] p4) {
        int[][] p = {p1, p2, p3, p4};
        int[] d = new int[6];
        int k = 0;
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < i; j++) {
                int x = p[i][0] - p[j][0], y = p[i][1] - p[j][1];
                d[k++] = x * x + y * y;
            }
        Arrays.sort(d);
        return d[0] > 0 && d[0] == d[1] && d[1] == d[2] && d[2] == d[3] && d[4] == d[5]
            && d[4] == 2 * d[0];
    }
}
```

## 本地复核

Python 3 通过 3 + 50 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
