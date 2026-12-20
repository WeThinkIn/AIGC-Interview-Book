# 174. 地下城游戏

困难 · 算法 · [原题](https://leetcode.cn/problems/dungeon-game/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../173/README.md) · [下一题](../175/README.md)

骑士只能右移或下移，途经各格后生命值始终为正。求所需的最小初始值。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/dungeon-game/submissions/764039154/) | 46/46 | 2 ms | 88.55% | 19.6 MB | 99.24% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 从终点倒推入格所需生命值

由右下角向左上角扫描，取右方与下方所需生命值的较小者，减去本格带来的变化，再与 1 取较大值。

### 为什么成立

进入下一格前只需满足一条可行路线的最低需求。抵消当前格的影响后得到入格下界，同时入格前至少存活。选择对应路线可达到这个下界。

时间复杂度为 `O(mn)`，辅助空间为 `O(n)，n 为列数`。

### 边界条件

终点后只需剩一滴血，其他越界方向设为无穷大。滚动数组须从右向左更新。

### Python 3

```python
class Solution:
    def calculateMinimumHP(self, dungeon):
        n = len(dungeon[0])
        need = [float("inf")] * (n + 1)
        need[n - 1] = 1
        for row in reversed(dungeon):
            for j in range(n - 1, -1, -1):
                value = min(need[j], need[j + 1]) - row[j]
                need[j] = max(1, value)
        return need[0]
```

## C++ 与 Java 的实现细节

从终点逆推进入每格前所需的最小生命值。选择下方或右方需求更小的一侧，扣掉当前格收益后至少保留一点。时间 O(mn)，空间 O(n)。

### C++

```cpp
class Solution {
public:
    int calculateMinimumHP(vector<vector<int>>& dungeon) {
        int m = dungeon.size(), n = dungeon[0].size();
        vector<int> dp(n + 1, INT_MAX);
        dp[n - 1] = 1;
        for (int i = m - 1; i >= 0; i--)
            for (int j = n - 1; j >= 0; j--)
                dp[j] = max(1, min(dp[j], dp[j + 1]) - dungeon[i][j]);
        return dp[0];
    }
};
```

### Java

```java
class Solution {
    public int calculateMinimumHP(int[][] dungeon) {
        int m = dungeon.length, n = dungeon[0].length;
        int[] dp = new int[n + 1];
        Arrays.fill(dp, Integer.MAX_VALUE);
        dp[n - 1] = 1;
        for (int i = m - 1; i >= 0; i--)
            for (int j = n - 1; j >= 0; j--)
                dp[j] = Math.max(1, Math.min(dp[j], dp[j + 1]) - dungeon[i][j]);
        return dp[0];
    }
}
```

## 本地复核

Python 3 通过 2 + 100 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
