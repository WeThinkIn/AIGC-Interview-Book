# 123. 买卖股票的最佳时机 III

困难 · 算法 · [原题](https://leetcode.cn/problems/best-time-to-buy-and-sell-stock-iii/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../122/README.md) · [下一题](../124/README.md)

最多进行两笔不重叠的股票交易，求可获得的最大利润。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/best-time-to-buy-and-sell-stock-iii/submissions/764037418/) | 214/214 | 45 ms | 99.93% | 30.2 MB | 98.71% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 两笔交易的四个现金余额

依次维护首次买入、首次卖出、第二次买入、第二次卖出后可能保有的最大现金。每个状态可沿用昨天的余额，也可由前一状态按今日价格转换。

### 为什么成立

任何合法方案都沿着四个阶段向前。每次取两种来源的最大值便保留了所有可能方案中的最优余额。同一天买入再卖出只会产生零收益。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

两次卖出初值都为零，因此可以少做交易。第二次买入时要计入第一笔利润。

### Python 3

```python
class Solution:
    def maxProfit(self, prices):
        buy1 = buy2 = -prices[0]
        sell1 = sell2 = 0
        for p in prices:
            if -p > buy1:
                buy1 = -p
            if buy1 + p > sell1:
                sell1 = buy1 + p
            if sell1 - p > buy2:
                buy2 = sell1 - p
            if buy2 + p > sell2:
                sell2 = buy2 + p
        return sell2
```

## C++ 与 Java 的实现细节

同时维护第一次买入、卖出及第二次买入、卖出后的最大余额。同日卖出再买入等价于维持原状态，无需额外数组。时间 O(n)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    int maxProfit(vector<int>& prices) {
        int first = INT_MIN, second = INT_MIN, sell1 = 0, sell2 = 0;
        for (int x : prices) {
            first = max(first, -x);
            sell1 = max(sell1, first + x);
            second = max(second, sell1 - x);
            sell2 = max(sell2, second + x);
        }
        return sell2;
    }
};
```

### Java

```java
class Solution {
    public int maxProfit(int[] prices) {
        int first = Integer.MIN_VALUE, second = Integer.MIN_VALUE, sell1 = 0, sell2 = 0;
        for (int x : prices) {
            first = Math.max(first, -x);
            sell1 = Math.max(sell1, first + x);
            second = Math.max(second, sell1 - x);
            sell2 = Math.max(sell2, second + x);
        }
        return sell2;
    }
}
```

## 本地复核

Python 3 通过 3 + 100 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
