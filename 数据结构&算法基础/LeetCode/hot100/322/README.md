# 322. 零钱兑换

Hot 100 · 第 85 题 · 动态规划

中等 · 算法 · [原题](https://leetcode.cn/problems/coin-change/) · [Hot 100 目录](../README.md) · [验证记录](verification.json) · [上一题](../279/README.md) · [下一题](../139/README.md)

给定几种面额的硬币，求凑出指定金额最少需要多少枚。

**数据范围与要求**　硬币种类为 1 到 12，每个面额在 1 到 2³¹−1 之间，数量不限。目标金额为 0 到 10,000，零金额不需要硬币，无法凑出时返回 −1。

Python 3 本次推荐[对照解](variant.py)。与内存击败率最高的版本相比，时间击败率高 0.71 个百分点，内存击败率低 4.99 个百分点。官网显示的内存均为 19.4 MB，此处按击败率区分。若优先内存，可看[基础解](main.py)。

C++ 本次推荐[基础解](solution.cpp)。时间击败率最高，内存击败率也不低于其他版本。

Java 本次推荐[基础解](Solution.java)。时间击败率最高，内存击败率也不低于其他版本。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3 · 基础解](main.py) | [官网通过](https://leetcode.cn/problems/coin-change/submissions/764030556/) | 191/191 | 303 ms | 99.29% | 19.4 MB | 68.04% |
| [Python 3 · 对照解](variant.py) | [官网通过](https://leetcode.cn/problems/coin-change/submissions/764236282/) | 191/191 | 9 ms | 100.00% | 19.4 MB | 63.05% |
| [C++ · 基础解](solution.cpp) | [官网通过](https://leetcode.cn/problems/coin-change/submissions/764185549/) | 191/191 | 13 ms | 96.02% | 17.4 MB | 93.82% |
| [C++ · 对照解](alternative.cpp) | [官网通过](https://leetcode.cn/problems/coin-change/submissions/764236303/) | 191/191 | 25 ms | 37.89% | 18.4 MB | 17.56% |
| [Java · 基础解](Solution.java) | [官网通过](https://leetcode.cn/problems/coin-change/submissions/764185596/) | 191/191 | 11 ms | 98.80% | 45.5 MB | 65.22% |
| [Java · 对照解](Alternative.java) | [官网通过](https://leetcode.cn/problems/coin-change/submissions/764236322/) | 191/191 | 13 ms | 68.13% | 45.6 MB | 47.14% |

</div>

## 先约去公因子，再做完全背包

丢掉超过目标的面额。若剩余面额的最大公因子不能整除金额则无解，否则同时约掉这个公因子。对每种面额 c，从 c 向上更新余额 x 的答案。

### 手推一例

输入为 `coins = [1,3,4]`，`amount = 6`。

输出 `2`。

每次先拿最大面额会得到 4+1+1，共三枚。检查面额 3 时，剩余金额 3 还能用一枚硬币凑出。因此 3+3 只用两枚，贪心选择在这里失效。

### 为什么成立

任一使用 c 的方案都可以取走一枚，剩下的金额是 x−c。正向扫描允许复用同一种硬币，保留旧值则覆盖不用它的方案。A 是约分后的目标，m 为可用面额数。

时间复杂度为 `O(mA)`，辅助空间为 `O(A + m)`。

### 边界条件

金额为零时无需硬币。倒序枚举余额会限制每种面额只能使用一次，与本题条件不符。

### 如何选解法

金额上界较小时，一维动态规划按金额求最少硬币数，时间 O(金额×币种数)。按使用的硬币数逐层搜索时，第一次到达目标就能返回。位集合能同时更新许多金额，但每轮都要限制有效位，面额远大于目标时应先跳过。

### Python 3 · 基础解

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

## Python 3 · 将同一层首次可达的金额压成位集合

从金额零开始，位集合左移 c 位就等于给所有可达金额加一枚面值 c 的硬币。每层合并全部面值的结果并剔除已经到达的金额，第一次覆盖目标就得到了最少硬币数。只考虑不超过目标的硬币，避免过大的移位。设目标为 A、面值数为 m、搜索层数为 D、一个机器字有 w 位，时间 O(m+D·m·⌈(A+1)/w⌉)，辅助空间 O(m+⌈(A+1)/w⌉)。

### Python 3 · 对照解

```python
class Solution:
    def coinChange(self, coins, amount):
        if amount == 0:
            return 0
        coins = [c for c in coins if c <= amount]
        if not coins:
            return -1
        if len(coins) == 1:
            return amount // coins[0] if amount % coins[0] == 0 else -1
        target = 1 << amount
        mask = (target << 1) - 1
        front = seen = 1
        depth = 0
        while front:
            depth += 1
            nxt = 0
            for coin in coins:
                nxt |= front << coin
            if nxt & target:
                return depth
            front = nxt & mask & ~seen
            seen |= front
        return -1
```

## C++ 与 Java 的实现细节

以硬币为外层，金额从小到大更新，让当前硬币可以重复取。金额 A 的不可能哨兵设为 A+1。时间 O(nA)，空间 O(A)。

### C++ · 基础解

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

## C++ · 把可达金额看作图中的节点

从零开始，每使用一枚硬币就移动到一个更大的金额。队列按已用硬币数逐层展开，第一次到达目标时的层数就是答案。每个金额至多入队一次。比较面值与剩余金额后再相加，可以避免面值极大时的溢出。目标为 A，面值数为 m，时间 O(mA)，辅助空间 O(A)。

### C++ · 对照解

```cpp
class Solution {
public:
    int coinChange(vector<int>& coins, int amount) {
        if (amount == 0) return 0;
        vector<char> seen(amount + 1);
        vector<int> queue{0};
        queue.reserve(amount + 1);
        int begin = 0, depth = 0;
        while (begin < queue.size()) {
            int end = queue.size();
            ++depth;
            while (begin < end) {
                int v = queue[begin++];
                for (int c : coins) {
                    if (c > amount - v) continue;
                    if (c == amount - v) return depth;
                    if (!seen[v + c]) {
                        seen[v + c] = 1;
                        queue.push_back(v + c);
                    }
                }
            }
        }
        return -1;
    }
};
```

## Java 实现

### Java · 基础解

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

## Java · 把可达金额看作图中的节点

从零开始，每使用一枚硬币就移动到一个更大的金额。队列按已用硬币数逐层展开，第一次到达目标时的层数就是答案。每个金额至多入队一次。比较面值与剩余金额后再相加，可以避免面值极大时的溢出。目标为 A，面值数为 m，时间 O(mA)，辅助空间 O(A)。

### Java · 对照解

```java
class Solution {
    public int coinChange(int[] coins, int amount) {
        if (amount == 0) return 0;
        boolean[] seen = new boolean[amount + 1];
        int[] queue = new int[amount + 1];
        int l = 0, r = 1, depth = 0;
        while (l < r) {
            int end = r;
            ++depth;
            while (l < end) {
                int x = queue[l++];
                for (int c : coins) {
                    if (c > amount - x) continue;
                    if (c == amount - x) return depth;
                    if (!seen[x + c]) {
                        seen[x + c] = true;
                        queue[r++] = x + c;
                    }
                }
            }
        }
        return -1;
    }
}
```

## 本地复核

Python 3 · 基础解 通过 3 + 45 组、Python 3 · 对照解 通过 3 + 45 组、C++ · 基础解 通过 3 + 9 组、C++ · 对照解 通过 3 + 9 组、Java · 基础解 通过 3 + 9 组、Java · 对照解 通过 3 + 9 组。

另用[手推例子](../examples.json)和边界输入逐版复核，这些检查单独统计。

本题另有 3,772 组输入用于[专项测试](../check_domains.py)。在 Hot 100 目录运行 `python3 -B check_domains.py --only 322` 可复测本题所有版本。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
