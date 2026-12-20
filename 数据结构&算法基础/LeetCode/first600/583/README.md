# 583. 两个字符串的删除操作

中等 · 算法 · [原题](https://leetcode.cn/problems/delete-operation-for-two-strings/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../582/README.md) · [下一题](../584/README.md)

只允许删除字符，求使两个单词相同的最少操作数。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/delete-operation-for-two-strings/submissions/764148573/) | 1306/1306 | 3 ms | 100.00% | 19.1 MB | 91.47% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 位集求最长公共子序列后计算删除量

把短串每个字符出现的位置编码为位集，按长串字符更新最长公共子序列的逐列增量。每保留一个公共字符，两侧各省一次删除。

### 为什么成立

公共子序列长度一行内每列最多增加一。新行的各次增加出现在旧增长区间内首个匹配点，最迟落在旧的增长位置。移位标出各区间开头，减法向首个可用位借位，再与原候选做掩码即可提取这些增长点。保留最长公共子序列使删除次数最少。

时间复杂度为 `O(m⌈n/w⌉) 个机器字操作，n 为较短串长度`，辅助空间为 `O(σ⌈n/w⌉) 个机器字，σ 为字符种数`。

### 边界条件

两串完全相同时无需删除。位集宽度由较短串决定，w 表示机器字位数。

### Python 3

```python
class Solution:
    def minDistance(self, word1, word2):
        if len(word1) < len(word2):
            word1, word2 = word2, word1
        masks = {}
        for i, c in enumerate(word2):
            masks[c] = masks.get(c, 0) | (1 << i)
        bits = 0
        for c in word1:
            x = masks.get(c, 0) | bits
            bits = x & ~(x - ((bits << 1) | 1))
        return len(word1) + len(word2) - 2 * bits.bit_count()
```

## C++ 与 Java 的实现细节

删除后两串完全相同，能保留的最大长度就是最长公共子序列的长度。只按短串长度分配一行动态规划状态，覆盖前暂存上一行左上角。时间 O(mn)，空间 O(min(m,n))。

### C++

```cpp
class Solution {
public:
    int minDistance(string word1, string word2) {
        if (word1.size() < word2.size()) word1.swap(word2);
        int m = word1.size(), n = word2.size();
        vector<int> dp(n + 1);
        for (char a : word1) {
            int prev = 0;
            for (int j = 1; j <= n; j++) {
                int old = dp[j];
                dp[j] = a == word2[j - 1] ? prev + 1 : max(dp[j], dp[j - 1]);
                prev = old;
            }
        }
        return m + n - 2 * dp[n];
    }
};
```

### Java

```java
class Solution {
    public int minDistance(String word1, String word2) {
        if (word1.length() < word2.length()) return minDistance(word2, word1);
        int m = word1.length(), n = word2.length();
        int[] dp = new int[n + 1];
        for (int i = 0; i < m; i++) {
            int prev = 0;
            for (int j = 1; j <= n; j++) {
                int old = dp[j];
                dp[j] =
                    word1.charAt(i) == word2.charAt(j - 1) ? prev + 1 : Math.max(dp[j], dp[j - 1]);
                prev = old;
            }
        }
        return m + n - 2 * dp[n];
    }
}
```

## 本地复核

Python 3 通过 2 + 50 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
