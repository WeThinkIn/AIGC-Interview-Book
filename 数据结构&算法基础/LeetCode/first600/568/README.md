# 568. 最大休假天数

困难 · 算法 · [原题](https://leetcode.cn/problems/maximum-vacation-days/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../567/README.md) · [下一题](../569/README.md)

从零号城市出发，每周可留在原地或乘一班直飞航班，最大化累计休假天数。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0500-0599/0568.Maximum%20Vacation%20Days/README.md)（CC BY-SA 4.0）核对题意和接口。方法签名依据公开资料整理，仍需与会员编辑器的当前模板核对。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](solution.py) | 会员题 · 仅本地 | — | — | — | — | — |
| [C++](solution.cpp) | 会员题 · 仅本地 | — | — | — | — | — |
| [Java](Solution.java) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 按周滚动城市状态

记录上一周结束时每个城市能获得的最大天数。枚举可达出发地及合法目的地，按目的地本周的天数更新独立新数组。

### 为什么成立

未来可选航班只依赖当前城市，抵达同城的较低分方案必然不优。每周只从旧状态转移保证最多乘一次飞机。

时间复杂度为 `O(kn²)，n 个城市，k 周`，辅助空间为 `O(n)`。

### 边界条件

不可达城市初始化为 −1。即使对角线航班为零，也始终允许留在原城市。

### Python 3

```python
class Solution:
    def maxVacationDays(self, flights, days):
        n = len(days)
        score = [0] + [-1] * (n - 1)
        for week in range(len(days[0])):
            future = [-1] * n
            for city, value in enumerate(score):
                if value < 0:
                    continue
                for dest, allowed in enumerate(flights[city]):
                    if allowed or dest == city:
                        future[dest] = max(future[dest], value + days[dest][week])
            score = future
        return max(score)
```

## C++ 与 Java 的实现细节

每周仅从上周可达的城市转移，可以原地停留或搭乘一班直飞航班。新数组先标记不可达，防止同一周连续飞行。n 座城市、k 周耗时 O(kn²)，滚动数组空间 O(n)。

### C++

```cpp
class Solution {
public:
    int maxVacationDays(vector<vector<int>>& flights, vector<vector<int>>& days) {
        int n = days.size();
        vector<int> dp(n, -1);
        dp[0] = 0;
        for (int w = 0; w < days[0].size(); w++) {
            vector<int> next(n, -1);
            for (int i = 0; i < n; i++)
                if (dp[i] >= 0)
                    for (int j = 0; j < n; j++)
                        if (i == j || flights[i][j] != 0)
                            next[j] = max(next[j], dp[i] + days[j][w]);
            dp.swap(next);
        }
        int best = 0;
        for (int x : dp)
            best = max(best, x);
        return best;
    }
};
```

### Java

```java
class Solution {
    public int maxVacationDays(int[][] flights, int[][] days) {
        int n = days.length;
        int[] dp = new int[n];
        Arrays.fill(dp, -1);
        dp[0] = 0;
        for (int w = 0; w < days[0].length; w++) {
            int[] next = new int[n];
            Arrays.fill(next, -1);
            for (int i = 0; i < n; i++)
                if (dp[i] >= 0)
                    for (int j = 0; j < n; j++)
                        if (i == j || flights[i][j] != 0)
                            next[j] = Math.max(next[j], dp[i] + days[j][w]);
            dp = next;
        }
        int best = 0;
        for (int x : dp)
            best = Math.max(best, x);
        return best;
    }
}
```

## 本地复核

Python 3 通过 100 项断言、C++ 通过 0 + 15 组、Java 通过 0 + 15 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
