# 309. 买卖股票的最佳时机含冷冻期

中等 · 算法 · [原题](https://leetcode.cn/problems/best-time-to-buy-and-sell-stock-with-cooldown/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../308/README.md) · [下一题](../310/README.md)

每次卖出后第二天不能买入，求无限次合法买卖的最大利润。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/best-time-to-buy-and-sell-stock-with-cooldown/submissions/764044109/) | 210/210 | 0 ms | 100.00% | 19.1 MB | 95.34% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 把刚卖出与可买入的空仓日分开

维护持股、今天刚卖出、空仓且今天没有卖出三个余额。今天买入只能使用昨天已经休息的现金，今天卖出只能从昨天持股转移。

### 为什么成立

这三个状态按收盘时是否持股以及当天是否卖出划分全部方案。刚卖出的状态只能在下一天转入休息，从而恰好执行一天冷冻期。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

三个状态须同时更新。若先更新休息状态再买入，就可能使用昨天刚卖出的现金。

### Python 3

```python
class Solution:
    def maxProfit(self, prices):
        hold = -prices[0]
        sold = rest = 0
        for p in prices:
            hold, sold, rest = max(hold, rest - p), hold + p, max(sold, rest)
        return max(sold, rest)
```

## C++ 与 Java 的实现细节

每天只用前一天的持股收益、前一天和前两天的空仓收益。买入从前两天的空仓转移，自动保留卖出后的冷冻日。时间 O(n)，辅助空间 O(1)。

### C++

```cpp
class Solution {
public:
    int maxProfit(vector<int>& prices) {
        int hold = -prices[0], cash = 0, prev = 0;
        for (int i = 1; i < prices.size(); i++) {
            int old = cash;
            cash = max(cash, hold + prices[i]);
            hold = max(hold, prev - prices[i]);
            prev = old;
        }
        return cash;
    }
};
```

### Java

```java
class Solution {
    public int maxProfit(int[] prices) {
        int hold = -prices[0], cash = 0, prev = 0;
        for (int i = 1; i < prices.length; i++) {
            int old = cash;
            cash = Math.max(cash, hold + prices[i]);
            hold = Math.max(hold, prev - prices[i]);
            prev = old;
        }
        return cash;
    }
}
```

## 本地复核

Python 3 通过 2 + 75 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
