# 10. 正则表达式匹配

困难 · 算法 · [原题](https://leetcode.cn/problems/regular-expression-matching/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../9/README.md) · [下一题](../11/README.md)

用普通字符、点号和星号组成的模式匹配整段文本。星号允许前一项重复任意次。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/regular-expression-matching/submissions/764033176/) | 354/354 | 4 ms | 86.31% | 19.3 MB | 37.17% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 把星号并到它前面的模式单元

先把 a* 一类组合视作一个单元。滚动数组由左向右更新。普通单元消耗一个字符并向前退一个单元，带星单元可以直接跳过，也可以匹配当前字符后继续保留。

### 为什么成立

设文本长 m、模式长 n。星号对应的零次和至少一次两种选择覆盖所有匹配方式。当前行左邻、上一行同列和上一行左邻分别对应这三种转移。

时间复杂度为 `O(mn)`，辅助空间为 `O(n)`。

### 边界条件

空文本只能匹配完全由可跳过单元组成的模式。点号只匹配一个字符，a* 也可以一个 a 都不匹配。

### Python 3

```python
class Solution:
    def isMatch(self, s: str, p: str) -> bool:
        # 第 j 位为真表示当前文本前缀能被前 j 个模式单元完整匹配。
        units = []
        for symbol in p:
            if symbol == "*":
                units[-1] = (units[-1][0], True)
            else:
                units.append((symbol, False))
        dp = [True] + [False] * len(units)
        for j, (_, repeat) in enumerate(units, 1):
            dp[j] = repeat and dp[j - 1]
        for ch in s:
            diagonal, dp[0] = dp[0], False
            for j, (pattern, repeat) in enumerate(units, 1):
                old = dp[j]
                match = pattern == "." or pattern == ch
                dp[j] = (
                    (dp[j - 1] or (match and old)) if repeat else (match and diagonal)
                )
                diagonal = old
        return dp[-1]
```

## C++ 与 Java 的实现细节

单行动态规划处理完整匹配。星号可以略过前一个模式单元，也可以再消费一个能匹配的字符。空文本先初始化可消去的星号对。时间 O(mn)，空间 O(n)。

### C++

```cpp
class Solution {
public:
    bool isMatch(string s, string p) {
        int m = s.size(), n = p.size();
        vector<char> dp(n + 1);
        dp[0] = true;
        for (int j = 2; j <= n; j++)
            if (p[j - 1] == '*') dp[j] = dp[j - 2];
        for (int i = 1; i <= m; i++) {
            bool diag = dp[0];
            dp[0] = false;
            for (int j = 1; j <= n; j++) {
                bool old = dp[j];
                char c = p[j - 1];
                if (c == '*')
                    dp[j] = dp[j - 2] || (old && (p[j - 2] == '.' || p[j - 2] == s[i - 1]));
                else
                    dp[j] = diag && (c == '.' || c == s[i - 1]);
                diag = old;
            }
        }
        return dp[n];
    }
};
```

### Java

```java
class Solution {
    public boolean isMatch(String s, String p) {
        int m = s.length(), n = p.length();
        boolean[] dp = new boolean[n + 1];
        dp[0] = true;
        for (int j = 2; j <= n; j++)
            if (p.charAt(j - 1) == '*')
                dp[j] = dp[j - 2];
        for (int i = 1; i <= m; i++) {
            boolean diag = dp[0];
            dp[0] = false;
            for (int j = 1; j <= n; j++) {
                boolean old = dp[j];
                char c = p.charAt(j - 1);
                if (c == '*')
                    dp[j] = dp[j - 2]
                        || (old
                            && (p.charAt(j - 2) == '.' || p.charAt(j - 2) == s.charAt(i - 1)));
                else
                    dp[j] = diag && (c == '.' || c == s.charAt(i - 1));
                diag = old;
            }
        }
        return dp[n];
    }
}
```

## 本地复核

Python 3 通过 3 + 100 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
