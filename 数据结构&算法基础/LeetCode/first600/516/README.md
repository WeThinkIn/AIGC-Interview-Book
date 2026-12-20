# 516. 最长回文子序列

中等 · 算法 · [原题](https://leetcode.cn/problems/longest-palindromic-subsequence/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../515/README.md) · [下一题](../517/README.md)

求字符串中最长回文子序列的长度。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/longest-palindromic-subsequence/submissions/764053287/) | 86/86 | 5 ms | 99.95% | 19.1 MB | 95.31% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 用位集压缩最长公共子序列

把原串与逆序串求最长公共子序列。每一行只存相邻列的增量位，旧增量与当前字符的匹配位合并，再用移位和减法保留各段首次增长的位置。

### 为什么成立

回文子序列必然在两串中共同出现。反过来，一条公共子序列在原串上的两组对应下标分别递增与递减，从交叉点两侧取较长的一半并镜像，能得到至少同长的回文。每行的增量只有零和一，从旧行每次增长的下一列开始，新行最早在匹配处或旧增长处加一。二进制减法从段首借位到首个置位，因而只留下这个最早位置。

时间复杂度为 `O(n⌈n/w⌉) 个机器字操作`，辅助空间为 `O(σ⌈n/w⌉) 个机器字，σ 为字符种数`。

### 边界条件

只需长度，不能把任意公共子序列直接当作回文。w 表示机器字位数，Python 大整数操作的耗时随位数增大。

### Python 3

```python
class Solution:
    def longestPalindromeSubseq(self, s):
        masks = {}
        for i, c in enumerate(reversed(s)):
            masks[c] = masks.get(c, 0) | (1 << i)
        bits = 0
        for c in s:
            matches = bits | masks[c]
            bits = matches & ~(matches - ((bits << 1) | 1))
        return bits.bit_count()
```

## C++ 与 Java 的实现细节

左端点从右往左移动，右端点向右扩张。若两端相等就用内层答案加二，否则取跳过一端的较大值。覆盖之前暂存旧值作为下个区间的内层答案。时间 O(n²)，空间 O(n)。

### C++

```cpp
class Solution {
public:
    int longestPalindromeSubseq(string s) {
        int n = s.size();
        vector<int> dp(n);
        for (int i = n - 1; i >= 0; i--) {
            int diag = 0;
            dp[i] = 1;
            for (int j = i + 1; j < n; j++) {
                int old = dp[j];
                dp[j] = s[i] == s[j] ? diag + 2 : max(dp[j], dp[j - 1]);
                diag = old;
            }
        }
        return dp[n - 1];
    }
};
```

### Java

```java
class Solution {
    public int longestPalindromeSubseq(String s) {
        int n = s.length();
        int[] dp = new int[n];
        for (int i = n - 1; i >= 0; i--) {
            int diag = 0;
            dp[i] = 1;
            for (int j = i + 1; j < n; j++) {
                int old = dp[j];
                dp[j] = s.charAt(i) == s.charAt(j) ? diag + 2 : Math.max(dp[j], dp[j - 1]);
                diag = old;
            }
        }
        return dp[n - 1];
    }
}
```

## 本地复核

Python 3 通过 2 + 50 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
