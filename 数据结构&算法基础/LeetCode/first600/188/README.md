# 188. 买卖股票的最佳时机 IV

困难 · 算法 · [原题](https://leetcode.cn/problems/best-time-to-buy-and-sell-stock-iv/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../187/README.md) · [下一题](../189/README.md)

最多完成 k 次买卖且任一时刻只能持有一股，求最大收益。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/best-time-to-buy-and-sell-stock-iv/submissions/764039350/) | 211/211 | 15 ms | 99.56% | 19.1 MB | 80.63% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 按交易上限维护持股与空仓余额

第 j 次买入可由至多 j−1 次交易后的空仓余额减去今日价格得到，卖出则由对应持仓余额加回价格。若 k 达到天数的一半，直接累加每日正差价。

### 为什么成立

每次买入或卖出只由合法的前一阶段转入，也可以什么都不做。逐日取最大值能覆盖所有交易方案。同一天的连续操作没有额外收益。

时间复杂度为 `O(nk)，上限足够大时为 O(n)`，辅助空间为 `O(k)，上限足够大时为 O(1)`。

### 边界条件

持股余额初值为首日价格的相反数。返回空仓余额，避免将手中股票误算为已实现利润。

### Python 3

```python
class Solution:
    def maxProfit(self, k, prices):
        if k == 0 or not prices:
            return 0
        n = len(prices)
        if k >= n // 2:
            return sum(max(0, prices[i] - prices[i - 1]) for i in range(1, n))
        cash = [0] * (k + 1)
        hold = [-prices[0]] * (k + 1)
        for p in prices:
            for j in range(1, k + 1):
                if cash[j - 1] - p > hold[j]:
                    hold[j] = cash[j - 1] - p
                if hold[j] + p > cash[j]:
                    cash[j] = hold[j] + p
        return cash[k]
```

## C++ 与 Java 的实现细节

按允许交易次数维护持仓和空仓余额。若次数上限足以覆盖全部上涨段，直接累计正差即可。一般时间 O(nk)，空间 O(k)，次数充足时降到 O(n) 时间和 O(1) 额外空间。

### C++

```cpp
class Solution {
public:
    int maxProfit(int k, vector<int>& prices) {
        int n = prices.size();
        if (k >= n / 2) {
            int ans = 0;
            for (int i = 1; i < n; i++) ans += max(0, prices[i] - prices[i - 1]);
            return ans;
        }
        vector<int> buy(k + 1, INT_MIN), sell(k + 1);
        for (int x : prices)
            for (int j = 1; j <= k; j++) {
                buy[j] = max(buy[j], sell[j - 1] - x);
                sell[j] = max(sell[j], buy[j] + x);
            }
        return sell[k];
    }
};
```

### Java

```java
class Solution {
    public int maxProfit(int k, int[] prices) {
        int n = prices.length;
        if (k >= n / 2) {
            int ans = 0;
            for (int i = 1; i < n; i++) ans += Math.max(0, prices[i] - prices[i - 1]);
            return ans;
        }
        int[] buy = new int[k + 1], sell = new int[k + 1];
        Arrays.fill(buy, Integer.MIN_VALUE);
        for (int x : prices)
            for (int j = 1; j <= k; j++) {
                buy[j] = Math.max(buy[j], sell[j - 1] - x);
                sell[j] = Math.max(sell[j], buy[j] + x);
            }
        return sell[k];
    }
}
```

## 本地复核

Python 3 通过 2 + 100 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
