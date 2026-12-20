# 115. 不同的子序列

困难 · 算法 · [原题](https://leetcode.cn/problems/distinct-subsequences/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../114/README.md) · [下一题](../116/README.md)

统计从源串中按原顺序选出目标串的不同下标方案数。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/distinct-subsequences/submissions/764037040/) | 66/66 | 150 ms | 81.41% | 19.2 MB | 92.01% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 只更新目标中匹配当前字符的位置

为目标串每个字符保存逆序下标列表。源串每读一个字符，就把匹配位置前一格的方案数累加到该位置。

### 为什么成立

原有计数代表跳过当前字符，新增计数代表选中当前字符。两种方案互斥，逆序更新保证一次读入只能使用一次。

时间复杂度为 `O(mn) 上界`，辅助空间为 `O(n)`。

### 边界条件

空目标的方案数为一。m 为源串长度，n 为目标长度，字符种类多时只更新命中位置可减少运算。

### Python 3

```python
class Solution:
    def numDistinct(self, s, t):
        if len(s) < len(t):
            return 0
        positions = {}
        for j in range(len(t), 0, -1):
            positions.setdefault(t[j - 1], []).append(j)
        dp = [1] + [0] * len(t)
        for c in s:
            for j in positions.get(c, ()):
                dp[j] += dp[j - 1]
        return dp[-1]
```

## C++ 与 Java 的实现细节

按目标串长度倒序更新，使同一个源字符不会被用两次。只涉及加法，可按 32 位模数累计，题目保证最终结果能表示为有符号整数。时间 O(mn)，空间 O(n)。

### C++

```cpp
class Solution {
public:
    int numDistinct(string s, string t) {
        int m = s.size(), n = t.size();
        if (m < n) return 0;
        vector<unsigned> dp(n + 1);
        dp[0] = 1;
        for (int i = 0; i < m; i++)
            for (int j = min(n, i + 1); j >= 1; j--)
                if (t[j - 1] == s[i]) dp[j] += dp[j - 1];
        return dp[n];
    }
};
```

### Java

```java
class Solution {
    public int numDistinct(String s, String t) {
        int m = s.length(), n = t.length();
        if (m < n)
            return 0;
        int[] dp = new int[n + 1];
        dp[0] = 1;
        for (int i = 0; i < m; i++)
            for (int j = Math.min(n, i + 1); j >= 1; j--)
                if (t.charAt(j - 1) == s.charAt(i))
                    dp[j] += dp[j - 1];
        return dp[n];
    }
}
```

## 本地复核

Python 3 通过 2 + 85 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
