# 474. 一和零

中等 · 算法 · [原题](https://leetcode.cn/problems/ones-and-zeroes/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../473/README.md) · [下一题](../475/README.md)

从二进制字符串中挑选尽量多的串，使零与一的总数分别不超过给定限制。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/ones-and-zeroes/submissions/764051340/) | 77/77 | 379 ms | 99.85% | 19.3 MB | 63.13% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 两种容量的零一背包

用二维表记录各预算组合下最多可选串数。统计当前串消耗的零和一，对预算的两个维度都倒序更新。

### 为什么成立

对每个串只有选和不选两种可能。选择它的方案来自扣除两种消耗后的旧状态再加一，倒序扫描保证不会再次用到本轮新值。

时间复杂度为 `O(S+tmn)，t 为串数，S 为总字符数`，辅助空间为 `O(mn)`。

### 边界条件

某个串可能只包含一种字符，仍要把两个维度都按倒序处理。

### Python 3

```python
class Solution:
    def findMaxForm(self, strs, m, n):
        dp = [[0] * (n + 1) for _ in range(m + 1)]
        for word in strs:
            zero = word.count("0")
            one = len(word) - zero
            for i in range(m, zero - 1, -1):
                row = dp[i]
                prev = dp[i - zero]
                for j in range(n, one - 1, -1):
                    if prev[j - one] >= row[j]:
                        row[j] = prev[j - one] + 1
        return dp[m][n]
```

## C++ 与 Java 的实现细节

两个预算分别表示还能使用的零和一。处理每个字符串时，两个容量维度都从大到小遍历，避免本轮重复选取。设字符串个数为 K，总字数为 S，时间 O(S+Kmn)，空间 O(mn)。

### C++

```cpp
class Solution {
public:
    int findMaxForm(vector<string>& strs, int m, int n) {
        vector<vector<int>> dp(m + 1, vector<int>(n + 1));
        for (auto& s : strs) {
            int z = count(s.begin(), s.end(), '0'), o = s.size() - z;
            for (int i = m; i >= z; i--)
                for (int j = n; j >= o; j--)
                    dp[i][j] = max(dp[i][j], 1 + dp[i - z][j - o]);
        }
        return dp[m][n];
    }
};
```

### Java

```java
class Solution {
    public int findMaxForm(String[] strs, int m, int n) {
        int[][] dp = new int[m + 1][n + 1];
        for (String s : strs) {
            int z = 0;
            for (int i = 0; i < s.length(); i++)
                if (s.charAt(i) == '0') z++;
            int o = s.length() - z;
            for (int i = m; i >= z; i--)
                for (int j = n; j >= o; j--)
                    dp[i][j] = Math.max(dp[i][j], 1 + dp[i - z][j - o]);
        }
        return dp[m][n];
    }
}
```

## 本地复核

Python 3 通过 2 + 65 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
