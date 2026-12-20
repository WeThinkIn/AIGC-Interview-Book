# 149. 直线上最多的点数

困难 · 算法 · [原题](https://leetcode.cn/problems/max-points-on-a-line/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../148/README.md) · [下一题](../150/README.md)

给定互不相同的平面整数点，求一条直线最多经过多少个点。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/max-points-on-a-line/submissions/764038380/) | 43/43 | 20 ms | 93.63% | 19.1 MB | 86.77% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 以最早的点为原点统计整数方向

固定一个基准点，将后方各点的方向向量约去最大公因数，统一方向符号，统计相同向量出现的次数并计入基准点。

### 为什么成立

穿过同一基准点的两条直线重合，当且仅当它们有相同的规范化方向。取最优直线上输入次序最早的点作基准时，其余点都会被计入。

时间复杂度为 `O(n² log C)，C 为坐标差的最大绝对值加一`，辅助空间为 `O(n)`。

### 边界条件

垂直线也要统一正负。剩余点总数不超过已有答案时可以结束。

### Python 3

```python
from math import gcd


class Solution:
    def maxPoints(self, points):
        best = 1
        for i, (x, y) in enumerate(points):
            if len(points) - i <= best:
                break
            count = {}
            for j in range(i + 1, len(points)):
                u, v = points[j]
                a, b = u - x, v - y
                d = gcd(a, b)
                if a < 0 or (a == 0 and b < 0):
                    d = -d
                slope = (a // d, b // d)
                count[slope] = count.get(slope, 1) + 1
                if count[slope] > best:
                    best = count[slope]
        return best
```

## C++ 与 Java 的实现细节

固定锚点，将坐标差约分并统一方向。题目坐标绝对值至多一万，约分后纵差的跨度小于十万，可用定长进位合并为整数键。期望 O(n² log C) 时间，C 为坐标跨度，辅助空间 O(n)。

### C++

```cpp
class Solution {
public:
    int maxPoints(vector<vector<int>>& points) {
        int n = points.size(), best = 0;
        for (int i = 0; i < n && best < n - i; i++) {
            unordered_map<long long, int> cnt;
            int same = 0;
            for (int j = i + 1; j < n; j++) {
                int x = points[j][0] - points[i][0], y = points[j][1] - points[i][1];
                int d = gcd(x, y);
                x /= d;
                y /= d;
                if (x < 0 || (x == 0 && y < 0)) {
                    x = -x;
                    y = -y;
                }
                long long key = 1LL * x * 100000 + y;
                same = max(same, ++cnt[key]);
            }
            best = max(best, same + 1);
        }
        return best;
    }
};
```

### Java

```java
class Solution {
    private int gcd(int x, int y) {
        while (y != 0) {
            int t = x % y;
            x = y;
            y = t;
        }
        return x;
    }
    public int maxPoints(int[][] points) {
        int n = points.length, best = 0;
        for (int i = 0; i < n && best < n - i; i++) {
            Map<Long, Integer> count = new HashMap<>();
            int same = 0;
            for (int j = i + 1; j < n; j++) {
                int x = points[j][0] - points[i][0], y = points[j][1] - points[i][1];
                int d = gcd(Math.abs(x), Math.abs(y));
                x /= d;
                y /= d;
                if (x < 0 || (x == 0 && y < 0)) {
                    x = -x;
                    y = -y;
                }
                same = Math.max(same, count.merge(100000L * x + y, 1, Integer::sum));
            }
            best = Math.max(best, same + 1);
        }
        return best;
    }
}
```

## 本地复核

Python 3 通过 2 + 100 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
