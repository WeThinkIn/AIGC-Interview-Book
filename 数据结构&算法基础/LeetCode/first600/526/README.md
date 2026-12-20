# 526. 优美的排列

中等 · 算法 · [原题](https://leetcode.cn/problems/beautiful-arrangement/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../525/README.md) · [下一题](../527/README.md)

求每一位的数字与位置至少有一方向可整除的排列数。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/beautiful-arrangement/submissions/764053819/) | 15/15 | 2 ms | 100.00% | 19.8 MB | 34.83% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 先选限制最严的位置，再按已用数字记忆化

给每个位置预先生成合法数字位集，按候选数量排序。递归时用已选数字的位数确定下一个位置，只枚举合法且尚未用过的位。

### 为什么成立

填入位置的次序不改变合法排列集合。固定该次序后，已用集合决定还剩哪些数字和位置，因此具有同一集合的前缀可以共用后续计数。

时间复杂度为 `O(n² + n·2ⁿ)`，辅助空间为 `O(2ⁿ)`。

### 边界条件

用两个整除条件的并集，位置和数字相等时只能计一次。

### Python 3

```python
from functools import cache


class Solution:
    def countArrangement(self, n):
        allowed = [
            sum(1 << (x - 1) for x in range(1, n + 1) if x % i == 0 or i % x == 0)
            for i in range(1, n + 1)
        ]
        allowed.sort(key=int.bit_count)

        @cache
        def visit(used):
            if used == (1 << n) - 1:
                return 1
            choices = allowed[used.bit_count()] & ~used
            total = 0
            while choices:
                bit = choices & -choices
                total += visit(used | bit)
                choices ^= bit
            return total

        return visit(0)
```

## C++ 与 Java 的实现细节

预先把每个位置能放的数字编码成位掩码。状态只记录已选集合，下一位置由置位数确定。逐次取最低置位枚举仍可用的候选。时间上界 O(n·2^n)，空间 O(2^n)。

### C++

```cpp
class Solution {
public:
    int countArrangement(int n) {
        vector<int> mask(n + 1), dp(1 << n);
        for (int i = 1; i <= n; i++)
            for (int v = 1; v <= n; v++)
                if (i % v == 0 || v % i == 0) mask[i] |= 1 << (v - 1);
        dp[0] = 1;
        for (int s = 0; s + 1 < dp.size(); s++) {
            int avail = mask[1 + __builtin_popcount(s)] & ~s;
            for (int x = avail; x; x &= x - 1)
                dp[s | (x & -x)] += dp[s];
        }
        return dp.back();
    }
};
```

### Java

```java
class Solution {
    public int countArrangement(int n) {
        int[] mask = new int[n + 1], dp = new int[1 << n];
        for (int i = 1; i <= n; i++)
            for (int v = 1; v <= n; v++)
                if (i % v == 0 || v % i == 0) mask[i] |= 1 << (v - 1);
        dp[0] = 1;
        for (int s = 0; s + 1 < dp.length; s++) {
            int avail = mask[1 + Integer.bitCount(s)] & ~s;
            for (int x = avail; x != 0; x &= x - 1)
                dp[s | (x & -x)] += dp[s];
        }
        return dp[dp.length - 1];
    }
}
```

## 本地复核

Python 3 通过 2 + 8 组、C++ 通过 2 + 6 组、Java 通过 2 + 6 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
