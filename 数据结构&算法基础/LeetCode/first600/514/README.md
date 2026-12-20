# 514. 自由之路

困难 · 算法 · [原题](https://leetcode.cn/problems/freedom-trail/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../513/README.md) · [下一题](../515/README.md)

转动圆环并按键，按顺序拼出给定字符串。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/freedom-trail/submissions/764053178/) | 303/303 | 24 ms | 96.00% | 18.9 MB | 100.00% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 按左右最近目标转移

按字符收集有序位置。每次从可能的当前位置二分查找两个方向最近的目标，更新到达代价。相邻相同字符不用再转动，按键次数最后一并加上。

### 为什么成立

沿任一方向去更远的相同字符，必先路过最近的那一个。提前在最近处按键再继续走原路线不会多走，故总有最优方案只考虑两个最近目标。

时间复杂度为 `O(n + mn log(n+1))，n 为环长，m 为关键词长度`，辅助空间为 `O(n)`。

### 边界条件

下标零与末尾相邻。初始位置是零，重复字符省下的是转动，按键次数仍等于关键词长度。

### Python 3

```python
from bisect import bisect_left
from collections import defaultdict


class Solution:
    def findRotateSteps(self, ring, key):
        where = defaultdict(list)
        for i, c in enumerate(ring):
            where[c].append(i)
        n = len(ring)
        cost = {0: 0}
        previous = None
        for c in key:
            if c == previous:
                continue
            previous = c
            indices = where[c]
            nxt = {}
            for i, steps in cost.items():
                t = bisect_left(indices, i)
                for j in (indices[t - 1], indices[t % len(indices)]):
                    gap = abs(i - j)
                    value = steps + min(gap, n - gap)
                    if j not in nxt or value < nxt[j]:
                        nxt[j] = value
            cost = nxt
        return min(cost.values()) + len(key)
```

## C++ 与 Java 的实现细节

状态记录表盘停在每个位置时的最少转动次数。顺时针和逆时针各绕两圈，沿相邻位置松弛，覆盖所有跨越起点的最短路径。每轮只保留当前字母的位置，连续相同字母省略旋转，按键次数统一加上。时间 O(mn)，空间 O(n)，n 为表盘长度。

### C++

```cpp
class Solution {
public:
    int findRotateSteps(string ring, string key) {
        int n = ring.size(), inf = 100000000;
        vector<int> dp(n, inf);
        dp[0] = 0;
        char prev = 0;
        for (char c : key) {
            if (c == prev) continue;
            prev = c;
            for (int j = 1; j < 2 * n; j++) {
                int i = j % n;
                dp[i] = min(dp[i], dp[(i + n - 1) % n] + 1);
            }
            for (int j = 2 * n - 2; j >= 0; j--) {
                int i = j % n;
                dp[i] = min(dp[i], dp[(i + 1) % n] + 1);
            }
            for (int i = 0; i < n; i++)
                if (ring[i] != c) dp[i] = inf;
        }
        int best = inf;
        for (int cost : dp)
            best = min(best, cost);
        return best + key.size();
    }
};
```

### Java

```java
class Solution {
    public int findRotateSteps(String ring, String key) {
        int n = ring.length(), inf = 100000000;
        int[] dp = new int[n];
        Arrays.fill(dp, inf);
        dp[0] = 0;
        char prev = 0;
        for (int t = 0; t < key.length(); t++) {
            char c = key.charAt(t);
            if (c == prev) continue;
            prev = c;
            for (int j = 1; j < 2 * n; j++) {
                int i = j % n;
                dp[i] = Math.min(dp[i], dp[(i + n - 1) % n] + 1);
            }
            for (int j = 2 * n - 2; j >= 0; j--) {
                int i = j % n;
                dp[i] = Math.min(dp[i], dp[(i + 1) % n] + 1);
            }
            for (int i = 0; i < n; i++)
                if (ring.charAt(i) != c) dp[i] = inf;
        }
        int best = inf;
        for (int cost : dp)
            best = Math.min(best, cost);
        return best + key.length();
    }
}
```

## 本地复核

Python 3 通过 2 + 50 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
