# 97. 交错字符串

中等 · 算法 · [原题](https://leetcode.cn/problems/interleaving-string/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../96/README.md) · [下一题](../98/README.md)

判断第三个字符串能否由另外两个字符串交错组成，各自内部顺序不能改变。

Python 3 推荐先看[对照解](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/interleaving-string/submissions/764036368/) | 107/107 | 5 ms | 66.30% | 19.3 MB | 43.27% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/interleaving-string/submissions/764158576/) | 107/107 | 0 ms | 100.00% | 19.1 MB | 90.40% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 滚动维护两个前缀的交错可达性

先检查总长度。以较短串为列，状态表示两个前缀能否恰好拼出目标的同长度前缀。读入新字符时，分别尝试把它接在第一串或第二串的末尾。

### 为什么成立

若最后一项来自第一串，就从旧行同列转移。若来自第二串，就从本行前一列转移。两类来源覆盖所有可能，满足任一类即可。

时间复杂度为 `O(mn + m + n)`，辅助空间为 `O(min(m,n) + 1)`。

### 边界条件

两个串的当前字符可能都等于目标字符，只做局部贪心会丢失另一种切分。空前缀需要单独初始化。

### Python 3 · 基础解

```python
class Solution:
    def isInterleave(self, s1: str, s2: str, s3: str) -> bool:
        if len(s1) + len(s2) != len(s3):
            return False
        if len(s1) < len(s2):
            s1, s2 = s2, s1
        dp = [True] + [False] * len(s2)
        for j, ch in enumerate(s2, 1):
            dp[j] = dp[j - 1] and ch == s3[j - 1]
        for i, x in enumerate(s1, 1):
            dp[0] = dp[0] and x == s3[i - 1]
            for j, y in enumerate(s2, 1):
                ch = s3[i + j - 1]
                dp[j] = (dp[j] and x == ch) or (dp[j - 1] and y == ch)
        return dp[-1]
```

## 沿反对角线用位集推进交错前缀

匹配目标串前 k 位后，以置位 i 表示第一个串已用 i 位，第二个串便使用了 k 减 i 位。预存第一个串的正序和第二个串的逆序字符掩码，移位对齐后同时推进所有可行位置。

使用第一个串时匹配的置位左移一位，使用第二个串时置位下标不变。两个集合取并恰好列出所有下一步交错方案。

时间为 O((m+n)⌈(m+n)/w⌉)，w 为整数存储块的位数，辅助空间为 O(m+n)，字符集大小固定。长度不符或没有任何可行置位时立即返回。移位量可能为负，需要改向左移。

### Python 3 · 对照解

```python
class Solution:
    def isInterleave(self, s1, s2, s3):
        if len(s1) + len(s2) != len(s3):
            return False
        if len(s1) > len(s2):
            s1, s2 = s2, s1
        n = len(s1)
        a, b = {}, {}
        for i, c in enumerate(s1):
            a[c] = a.get(c, 0) | (1 << i)
        for j, c in enumerate(reversed(s2)):
            b[c] = b.get(c, 0) | (1 << j)
        mask = 1
        for k, c in enumerate(s3):
            shift = len(s2) - 1 - k
            bits = b.get(c, 0)
            mask = ((mask & a.get(c, 0)) << 1) | (
                mask & ((bits >> shift) if shift >= 0 else (bits << -shift))
            )
            if not mask:
                return False
        return bool(mask & (1 << n))
```

## C++ 与 Java 的实现细节

先验证长度和，再按短串长度分配状态。当前位置既能从上一行追加第一串字符，也能从本行左侧追加第二串字符。时间 O((m+1)(n+1))，空间 O(min(m,n)+1)。

### C++

```cpp
class Solution {
public:
    bool isInterleave(string s1, string s2, string s3) {
        if (s1.size() + s2.size() != s3.size()) return false;
        if (s1.size() < s2.size()) return isInterleave(s2, s1, s3);
        int n = s2.size();
        vector<char> dp(n + 1);
        dp[0] = true;
        for (int j = 1; j <= n; j++) dp[j] = dp[j - 1] && s2[j - 1] == s3[j - 1];
        for (int i = 1; i <= s1.size(); i++) {
            dp[0] = dp[0] && s1[i - 1] == s3[i - 1];
            for (int j = 1; j <= n; j++) {
                char c = s3[i + j - 1];
                dp[j] = (dp[j] && s1[i - 1] == c) || (dp[j - 1] && s2[j - 1] == c);
            }
        }
        return dp[n];
    }
};
```

### Java

```java
class Solution {
    public boolean isInterleave(String s1, String s2, String s3) {
        if (s1.length() + s2.length() != s3.length())
            return false;
        if (s1.length() < s2.length())
            return isInterleave(s2, s1, s3);
        int n = s2.length();
        boolean[] dp = new boolean[n + 1];
        dp[0] = true;
        for (int j = 1; j <= n; j++) dp[j] = dp[j - 1] && s2.charAt(j - 1) == s3.charAt(j - 1);
        for (int i = 1; i <= s1.length(); i++) {
            dp[0] = dp[0] && s1.charAt(i - 1) == s3.charAt(i - 1);
            for (int j = 1; j <= n; j++) {
                char c = s3.charAt(i + j - 1);
                dp[j] =
                    (dp[j] && s1.charAt(i - 1) == c) || (dp[j - 1] && s2.charAt(j - 1) == c);
            }
        }
        return dp[n];
    }
}
```

## 本地复核

基础解 通过 3 + 32 组、对照解 通过 3 + 32 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
