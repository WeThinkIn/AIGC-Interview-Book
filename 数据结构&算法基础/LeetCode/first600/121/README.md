# 121. 买卖股票的最佳时机

简单 · 算法 · [原题](https://leetcode.cn/problems/best-time-to-buy-and-sell-stock/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../120/README.md) · [下一题](../122/README.md)

只允许先买后卖至多一次，求最大可得利润。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/best-time-to-buy-and-sell-stock/submissions/764030170/) | 213/213 | 24 ms | 96.74% | 28 MB | 92.83% |
| [C++](solution.cpp) | [官网通过](https://leetcode.cn/problems/best-time-to-buy-and-sell-stock/submissions/764171765/) | 213/213 | 0 ms | 100.00% | 95 MB | 94.16% |
| [Java](Solution.java) | [官网通过](https://leetcode.cn/problems/best-time-to-buy-and-sell-stock/submissions/764171820/) | 213/213 | 1 ms | 100.00% | 92.6 MB | 57.79% |

</div>

## 保存卖出日之前的最低买价

从左到右维护见过的最低价格。读到更低价时替换最低买价，否则计算以今天为卖出日的利润并更新历史最大值。

### 为什么成立

一旦确定卖出日，所有更高的历史买价都不可能优于最低买价。枚举每个卖出日就覆盖了所有可能的最优交易。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

全程下跌时可以选择不交易，答案为零。不能直接用全局最高价减最低价，最低价可能发生在最高价之后。

### Python 3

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

## C++ 与 Java 的实现细节

遍历到某天时只需知道此前最低买入价格。先更新最低价再计算收益，不交易时保留零。时间 O(n)，空间 O(1)。

### C++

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

### Java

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

## 本地复核

Python 3 通过 2 + 45 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
