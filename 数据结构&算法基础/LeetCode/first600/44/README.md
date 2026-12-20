# 44. 通配符匹配

困难 · 算法 · [原题](https://leetcode.cn/problems/wildcard-matching/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../43/README.md) · [下一题](../45/README.md)

问号匹配一个字符，星号独立匹配任意长度的字符，判断能否覆盖整个文本。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/wildcard-matching/submissions/764034047/) | 1812/1812 | 9 ms | 83.46% | 19.1 MB | 89.37% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 失配时让最近的星号再多吸收一个字符

遇到星号先让它匹配空串，同时记录模式位置和文本位置。发生冲突时，把最近星号覆盖的右端向后移一格，重新尝试星号后的固定片段。

### 为什么成立

两个星号之间的片段一旦找到最早的匹配，越早结束就给下一个星号留下越多可用字符。任何更晚的结束都可以让下一个星号吸收多出的部分，所以无需回溯到更早的星号。

时间复杂度为 `最坏 O(mn + m + n)`，辅助空间为 `O(1)`。

### 边界条件

文本用完时，剩余模式必须全是星号。长重复前缀加末位失配会让同一片段被反复扫描，因此最坏时间不能写成线性。

### Python 3

```python
class Solution:
    def isMatch(self, s: str, p: str) -> bool:
        i = j = 0
        star = -1
        start = 0
        while i < len(s):
            if j < len(p) and (p[j] == "?" or p[j] == s[i]):
                i += 1
                j += 1
            elif j < len(p) and p[j] == "*":
                star, start = j, i
                j += 1
            elif star != -1:
                start += 1
                i, j = start, star + 1
            else:
                return False
        while j < len(p) and p[j] == "*":
            j += 1
        return j == len(p)
```

## C++ 与 Java 的实现细节

通配符星号可匹配空串或再消费一个字符，问号只能消费一个。用滚动数组保存旧行，并单独保存旧左上值。时间 O(nm)，空间 O(m)。

### C++

```cpp
class Solution {
public:
    bool isMatch(string s, string p) {
        int n = s.size(), m = p.size();
        vector<char> dp(m + 1);
        dp[0] = true;
        for (int j = 1; j <= m && p[j - 1] == '*'; j++) dp[j] = true;
        for (int i = 0; i < n; i++) {
            bool diag = dp[0];
            dp[0] = false;
            for (int j = 1; j <= m; j++) {
                bool old = dp[j];
                char c = p[j - 1];
                dp[j] = c == '*' ? (dp[j - 1] || old) : diag && (c == '?' || s[i] == c);
                diag = old;
            }
        }
        return dp[m];
    }
};
```

### Java

```java
class Solution {
    public boolean isMatch(String s, String p) {
        int n = s.length(), m = p.length();
        boolean[] dp = new boolean[m + 1];
        dp[0] = true;
        for (int j = 1; j <= m && p.charAt(j - 1) == '*'; j++) dp[j] = true;
        for (int i = 0; i < n; i++) {
            boolean diag = dp[0];
            dp[0] = false;
            for (int j = 1; j <= m; j++) {
                boolean old = dp[j];
                char c = p.charAt(j - 1);
                dp[j] = c == '*' ? (dp[j - 1] || old) : diag && (c == '?' || s.charAt(i) == c);
                diag = old;
            }
        }
        return dp[m];
    }
}
```

## 本地复核

Python 3 通过 3 + 100 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
