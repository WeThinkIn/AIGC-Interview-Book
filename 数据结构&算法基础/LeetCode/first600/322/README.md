# 322. 零钱兑换

中等 · 算法 · [原题](https://leetcode.cn/problems/coin-change/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../321/README.md) · [下一题](../323/README.md)

给出可无限使用的正面额硬币，找凑成指定金额所需的最少枚数，无法凑成时返回 −1。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/coin-change/submissions/764030556/) | 191/191 | 303 ms | 99.29% | 19.4 MB | 68.04% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 先约去公因子，再做完全背包

丢掉超过目标的面额。若剩余面额的最大公因子不能整除金额则无解，否则同时约掉这个公因子。对每种面额 c，从 c 向上更新余额 x 的答案。

### 为什么成立

任一使用 c 的方案都可以取走一枚，剩下的金额是 x−c。正向扫描允许复用同一种硬币，保留旧值则覆盖不用它的方案。A 是约分后的目标，m 为可用面额数。

时间复杂度为 `O(mA)`，辅助空间为 `O(A + m)`。

### 边界条件

金额为零时无需硬币。倒序枚举余额会限制每种面额只能使用一次，与本题条件不符。

### Python 3

```python
from math import gcd


class Solution:
    def coinChange(self, coins, amount):
        if amount == 0:
            return 0
        coins = [c for c in coins if c <= amount]
        if not coins:
            return -1
        step = gcd(*coins)
        if amount % step:
            return -1
        amount //= step
        dp = [0] + [amount + 1] * amount
        for coin in coins:
            coin //= step
            for x in range(coin, amount + 1):
                pick = dp[x - coin] + 1
                if pick < dp[x]:
                    dp[x] = pick
        return dp[amount] if dp[amount] <= amount else -1
```

## C++ 与 Java 的实现细节

以硬币为外层，金额从小到大更新，让当前硬币可以重复取。金额 A 的不可能哨兵设为 A+1。时间 O(nA)，空间 O(A)。

### C++

```cpp
class Solution {
public:
    int coinChange(vector<int>& coins, int amount) {
        vector<int> dp(amount + 1, amount + 1);
        dp[0] = 0;
        for (int c : coins)
            for (int v = c; v <= amount; v++) dp[v] = min(dp[v], dp[v - c] + 1);
        return dp[amount] > amount ? -1 : dp[amount];
    }
};
```

### Java

```java
class Solution {
    public int coinChange(int[] coins, int amount) {
        int[] dp = new int[amount + 1];
        Arrays.fill(dp, amount + 1);
        dp[0] = 0;
        for (int c : coins)
            for (int v = c; v <= amount; v++) dp[v] = Math.min(dp[v], dp[v - c] + 1);
        return dp[amount] > amount ? -1 : dp[amount];
    }
}
```

## 本地复核

Python 3 通过 3 + 45 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
