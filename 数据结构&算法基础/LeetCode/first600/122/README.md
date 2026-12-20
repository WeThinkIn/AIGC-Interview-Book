# 122. 买卖股票的最佳时机 II

中等 · 算法 · [原题](https://leetcode.cn/problems/best-time-to-buy-and-sell-stock-ii/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../121/README.md) · [下一题](../123/README.md)

在最多持有一股且交易次数不限时，求最大收益。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/best-time-to-buy-and-sell-stock-ii/submissions/764037343/) | 203/203 | 1 ms | 84.78% | 20.1 MB | 84.70% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 累加相邻两天的正收益

把任意一段持仓的利润拆成相邻日差价，只累加上涨的差价。

### 为什么成立

每笔交易的利润是这段日差价的和，不会超过其中全部正差价之和。连续上涨的区间可由一笔交易实现，所以这个上界可达。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

没有手续费和冷冻期才能直接累加。价格相同的两天贡献为零。

### Python 3

```python
class Solution:
    def maxProfit(self, prices):
        profit = 0
        for i in range(1, len(prices)):
            gain = prices[i] - prices[i - 1]
            if gain > 0:
                profit += gain
        return profit
```

## C++ 与 Java 的实现细节

多个连续上涨日的差额之和等于整段持有的利润，没有手续费和次数限制时逐日收集所有正差即可。时间 O(n)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    int maxProfit(vector<int>& prices) {
        int profit = 0;
        for (int i = 1; i < prices.size(); i++) profit += max(0, prices[i] - prices[i - 1]);
        return profit;
    }
};
```

### Java

```java
class Solution {
    public int maxProfit(int[] prices) {
        int profit = 0;
        for (int i = 1; i < prices.length; i++)
            profit += Math.max(0, prices[i] - prices[i - 1]);
        return profit;
    }
}
```

## 本地复核

Python 3 通过 3 + 100 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
