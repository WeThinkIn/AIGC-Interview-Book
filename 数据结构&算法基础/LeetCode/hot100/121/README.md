# 121. 买卖股票的最佳时机

Hot 100 · 第 77 题 · 贪心算法

简单 · 算法 · [原题](https://leetcode.cn/problems/best-time-to-buy-and-sell-stock/) · [Hot 100 目录](../README.md) · [验证记录](verification.json) · [上一题](../295/README.md) · [下一题](../55/README.md)

从给定的每日股价中找出一次交易能获得的最大利润。

**数据范围与要求**　有 1 到 100,000 天的价格，每天价格为 0 到 10,000。最多交易一次，买入必须早于卖出，无法获利时返回 0。

Python 3 本次推荐[基础解](main.py)。时间击败率最高，内存击败率也不低于其他版本。

C++ 本次推荐[基础解](solution.cpp)。时间击败率最高，内存击败率也不低于其他版本。

Java 本次推荐[基础解](Solution.java)。时间击败率最高，内存击败率也不低于其他版本。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3 · 基础解](main.py) | [官网通过](https://leetcode.cn/problems/best-time-to-buy-and-sell-stock/submissions/764030170/) | 213/213 | 24 ms | 96.74% | 28 MB | 92.83% |
| [Python 3 · 对照解](variant.py) | [官网通过](https://leetcode.cn/problems/best-time-to-buy-and-sell-stock/submissions/764234295/) | 213/213 | 35 ms | 91.74% | 28.3 MB | 34.49% |
| [C++ · 基础解](solution.cpp) | [官网通过](https://leetcode.cn/problems/best-time-to-buy-and-sell-stock/submissions/764171765/) | 213/213 | 0 ms | 100.00% | 95 MB | 94.16% |
| [C++ · 对照解](alternative.cpp) | [官网通过](https://leetcode.cn/problems/best-time-to-buy-and-sell-stock/submissions/764234331/) | 213/213 | 2 ms | 39.76% | 95.1 MB | 64.78% |
| [Java · 基础解](Solution.java) | [官网通过](https://leetcode.cn/problems/best-time-to-buy-and-sell-stock/submissions/764171820/) | 213/213 | 1 ms | 100.00% | 92.6 MB | 57.79% |
| [Java · 对照解](Alternative.java) | [官网通过](https://leetcode.cn/problems/best-time-to-buy-and-sell-stock/submissions/764234372/) | 213/213 | 2 ms | 43.90% | 93 MB | 6.74% |

</div>

## 保存卖出日之前的最低买价

从左到右维护见过的最低价格。读到更低价时替换最低买价，否则计算以今天为卖出日的利润并更新历史最大值。

### 手推一例

输入为 `prices = [8,3,6,1,4,7]`。

输出 `6`。

在价格 6 卖出时，此前的最低价为 3，利润是 3。后来价格降到 1，再等到 7 卖出可赚 6。开头的 8 无法与后面才出现的低价组成交易。

### 为什么成立

一旦确定卖出日，所有更高的历史买价都不可能优于最低买价。枚举每个卖出日就覆盖了所有可能的最优交易。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

全程下跌时可以选择不交易，答案为零。不能直接用全局最高价减最低价，最低价可能发生在最高价之后。

### 如何选解法

从左往右扫，今天作为卖出日，只需要此前的最低价。从右往左扫，今天作为买入日，只需要此后的最高价。若价格逐日到达就选前者。只允许一笔交易，不能把多段上涨的收益全加在一起。

### Python 3 · 基础解

```python
class Solution:
    def maxProfit(self, prices):
        low = prices[0]
        best = 0
        for p in prices:
            if p < low:
                low = p
            elif p - low > best:
                best = p - low
        return best
```

## Python 3 · 反向扫描可用的最高卖价

从右向左枚举买入日，保留它之后的最高卖价。先计算当天买入能赚多少，再把当天价格并入候选卖价。若所有差值都为负就放弃交易。时间 O(n)，辅助空间 O(1)。

### Python 3 · 对照解

```python
class Solution:
    def maxProfit(self, prices):
        high = prices[-1]
        profit = 0
        for i in range(len(prices) - 2, -1, -1):
            x = prices[i]
            if x > high:
                high = x
            elif high - x > profit:
                profit = high - x
        return profit
```

## C++ 与 Java 的实现细节

遍历到某天时只需知道此前最低买入价格。先更新最低价再计算收益，不交易时保留零。时间 O(n)，空间 O(1)。

### C++ · 基础解

```cpp
class Solution {
public:
    int maxProfit(vector<int>& prices) {
        int low = INT_MAX, best = 0;
        for (int price : prices) {
            low = min(low, price);
            best = max(best, price - low);
        }
        return best;
    }
};
```

## C++ · 反向扫描可用的最高卖价

从右向左枚举买入日，保留它之后的最高卖价。先计算当天买入能赚多少，再把当天价格并入候选卖价。若所有差值都为负就放弃交易。时间 O(n)，辅助空间 O(1)。

### C++ · 对照解

```cpp
class Solution {
public:
    int maxProfit(vector<int>& prices) {
        int n = prices.size(), high = prices[n - 1], best = 0;
        for (int i = n - 2; i >= 0; --i) {
            if (prices[i] > high)
                high = prices[i];
            else
                best = max(best, high - prices[i]);
        }
        return best;
    }
};
```

## Java 实现

### Java · 基础解

```java
class Solution {
    public int maxProfit(int[] prices) {
        int low = Integer.MAX_VALUE, best = 0;
        for (int price : prices) {
            low = Math.min(low, price);
            best = Math.max(best, price - low);
        }
        return best;
    }
}
```

## Java · 反向扫描可用的最高卖价

从右向左枚举买入日，保留它之后的最高卖价。先计算当天买入能赚多少，再把当天价格并入候选卖价。若所有差值都为负就放弃交易。时间 O(n)，辅助空间 O(1)。

### Java · 对照解

```java
class Solution {
    public int maxProfit(int[] prices) {
        int n = prices.length, high = prices[n - 1], best = 0;
        for (int i = n - 2; i >= 0; --i) {
            if (prices[i] > high)
                high = prices[i];
            else
                best = Math.max(best, high - prices[i]);
        }
        return best;
    }
}
```

## 本地复核

Python 3 · 基础解 通过 2 + 45 组、Python 3 · 对照解 通过 2 + 45 组、C++ · 基础解 通过 2 + 9 组、C++ · 对照解 通过 2 + 9 组、Java · 基础解 通过 2 + 9 组、Java · 对照解 通过 2 + 9 组。

另用[手推例子](../examples.json)和边界输入逐版复核，这些检查单独统计。

本题另有 3,279 组输入用于[专项测试](../check_domains.py)。在 Hot 100 目录运行 `python3 -B check_domains.py --only 121` 可复测本题所有版本。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
