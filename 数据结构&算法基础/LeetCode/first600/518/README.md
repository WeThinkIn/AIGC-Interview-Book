# 518. 零钱兑换 II

中等 · 算法 · [原题](https://leetcode.cn/problems/coin-change-ii/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../517/README.md) · [下一题](../519/README.md)

统计不限数量的硬币凑出目标金额的组合数。

Python 3 推荐先看[对照解](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/coin-change-ii/submissions/764053400/) | 32/32 | 197 ms | 65.45% | 19.2 MB | 87.97% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/coin-change-ii/submissions/764161012/) | 32/32 | 119 ms | 100.00% | 19.1 MB | 97.67% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 按面额逐层加入组合

按面额遍历，每种面额从小到大更新可凑金额的方案数。新加入的组合都可从少用一枚当前硬币的组合扩展。

### 为什么成立

凑出某个金额的方案分为不用当前硬币和至少用一枚两类，后者去掉一枚后正好对应更新过的较小金额。按固定面额顺序引入不会计算排列。

时间复杂度为 `O(mA)，m 为面额数，A 为目标金额`，辅助空间为 `O(A)`。

### 边界条件

金额为零有一种空组合。金额倒序更新会将同种硬币限制为一枚。

### Python 3 · 基础解

```python
class Solution:
    def change(self, amount, coins):
        ways = [1] + [0] * amount
        for c in coins:
            for total in range(c, amount + 1):
                ways[total] += ways[total - c]
        return ways[amount]
```

## 按可用面额的最大公约数缩小背包

先过滤金额以上的面额。若其余面额的公约数整除目标，就把面额和目标同时除以它，再从只用最小面额能组成的金额开始计数。

等比缩小面额不会改变任一种硬币的选取次数。按面额逐层、按金额递增更新，取用当前面额的组合只从同层更小金额转移，因此每种组合只计算一次。

时间为 O(n log n+nA/g)，A 为金额，g 为有效面额最大公约数，辅助空间为 O(n+A/g)。目标为零有一个空组合。没有可用面额或公约数不整除目标时没有解。

### Python 3 · 对照解

```python
from math import gcd


class Solution:
    def change(self, amount, coins):
        if not amount:
            return 1
        valid = [v for v in coins if v <= amount]
        if not valid:
            return 0
        g = gcd(*valid)
        if amount % g:
            return 0
        amount //= g
        values = sorted(x // g for x in valid)
        ways = [0] * (amount + 1)
        for x in range(0, amount + 1, values[0]):
            ways[x] = 1
        for v in values[1:]:
            for x in range(v, amount + 1):
                ways[x] += ways[x - v]
        return ways[-1]
```

## C++ 与 Java 的实现细节

外层枚举硬币种类，内层金额升序，让当前硬币可以重复用，同时避免重复计入排列。用宽整数计算并在 int 上限处饱和，非负计数不会因其他金额的溢出而影响最终答案。时间 O(硬币种数×金额)，空间 O(金额+1)。

### C++

```cpp
class Solution {
public:
    int change(int amount, vector<int>& coins) {
        vector<int> dp(amount + 1);
        dp[0] = 1;
        for (int x : coins)
            for (int j = x; j <= amount; j++)
                dp[j] = (int)min((long long)INT_MAX, (long long)dp[j] + dp[j - x]);
        return dp[amount];
    }
};
```

### Java

```java
class Solution {
    public int change(int amount, int[] coins) {
        int[] dp = new int[amount + 1];
        dp[0] = 1;
        for (int x : coins)
            for (int j = x; j <= amount; j++)
                dp[j] = (int) Math.min((long) Integer.MAX_VALUE, (long) dp[j] + dp[j - x]);
        return dp[amount];
    }
}
```

## 本地复核

基础解 通过 3 + 50 组、对照解 通过 3 + 50 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
