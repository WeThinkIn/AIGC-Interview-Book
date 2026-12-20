# 214. 最短回文串

困难 · 算法 · [原题](https://leetcode.cn/problems/shortest-palindrome/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../213/README.md) · [下一题](../215/README.md)

只能在字符串前面添加字符，求能得到的最短回文串。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/shortest-palindrome/submissions/764042338/) | 128/128 | 40 ms | 86.78% | 23.2 MB | 24.67% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 用前缀函数找最长回文前缀

把原串、分隔符和反串拼接起来，计算 KMP 前缀函数。末项给出最长回文前缀长度，把其余后缀翻转后补到最前面。

### 为什么成立

原串中能与反串后缀相等的前缀必然等于自身翻转。前补字符要与原串末尾逐个配对，所以剩下的前缀越长，需要补的字符就越少。

时间复杂度为 `O(n)`，辅助空间为 `O(n)`。

### 边界条件

分隔符须不在输入字母表内，防止匹配跨过边界。空串对应的匹配长度为零。

### Python 3

```python
class Solution:
    def shortestPalindrome(self, s):
        rev = s[::-1]
        text = s + "#" + rev
        pi = [0] * len(text)
        j = 0
        for i in range(1, len(text)):
            while j and text[i] != text[j]:
                j = pi[j - 1]
            if text[i] == text[j]:
                j += 1
            pi[i] = j
        return rev[: len(s) - j] + s
```

## C++ 与 Java 的实现细节

先为原串构造 KMP 前缀函数，再逆序读入原串。扫描结束时的匹配长度恰为最长回文前缀长度，剩余后缀反转后补到前面即可。时间、辅助空间均为 O(n)。

### C++

```cpp
class Solution {
public:
    string shortestPalindrome(string s) {
        int n = s.size();
        vector<int> pi(n);
        for (int i = 1, j = 0; i < n; i++) {
            while (j && s[i] != s[j])
                j = pi[j - 1];
            if (s[i] == s[j]) ++j;
            pi[i] = j;
        }
        int j = 0;
        for (int i = n - 1; i >= 0; i--) {
            while (j && s[i] != s[j])
                j = pi[j - 1];
            if (s[i] == s[j]) j++;
        }
        return string(s.rbegin(), s.rbegin() + n - j) + s;
    }
};
```

### Java

```java
class Solution {
    public String shortestPalindrome(String s) {
        int n = s.length();
        int[] pi = new int[n];
        for (int i = 1, j = 0; i < n; i++) {
            while (j > 0 && s.charAt(i) != s.charAt(j))
                j = pi[j - 1];
            if (s.charAt(i) == s.charAt(j)) ++j;
            pi[i] = j;
        }
        int j = 0;
        for (int i = n - 1; i >= 0; i--) {
            while (j > 0 && s.charAt(i) != s.charAt(j))
                j = pi[j - 1];
            if (s.charAt(i) == s.charAt(j)) j++;
        }
        return new StringBuilder(2 * n - j).append(s, j, n).reverse().append(s).toString();
    }
}
```

## 本地复核

Python 3 通过 2 + 101 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
