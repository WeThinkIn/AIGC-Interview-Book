# 471. 编码最短长度的字符串

困难 · 算法 · [原题](https://leetcode.cn/problems/encode-string-with-shortest-length/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../470/README.md) · [下一题](../472/README.md)

用次数和方括号表示重复片段，使整个字符串的编码最短。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0400-0499/0471.Encode%20String%20with%20Shortest%20Length/README.md)（CC BY-SA 4.0）核对题意和接口。方法签名依据公开资料整理，仍需与会员编辑器的当前模板核对。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](solution.py) | 会员题 · 仅本地 | — | — | — | — | — |
| [C++](solution.cpp) | 会员题 · 仅本地 | — | — | — | — | — |
| [Java](Solution.java) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 区间动态规划与重复周期

对每个区间保留原串，尝试左右切分和整段重复。把子串接到自身后面可找最小循环位移，再检查能整除长度的周期倍数。

### 为什么成立

最外层结构若有多个部分，必定能在某次切分中拆开。若只有一层重复，基本片段长度一定是循环周期的倍数，内层最短编码已计算。

时间复杂度为 `O(n³) 次候选检查，计入字符串复制的保守上界 O(n⁴)`，辅助空间为 `O(n³)，包含各区间的字符串`。

### 边界条件

长度四以内无法缩短。只有结果严格变短时才替换原文，可避免把短片段无益地加上括号。

### Python 3

```python
class Solution:
    def encode(self, s):
        n = len(s)
        dp = [[""] * (n + 1) for _ in range(n)]
        for i in range(n - 1, -1, -1):
            for j in range(i + 1, n + 1):
                raw = s[i:j]
                best = raw
                length = j - i
                if length > 4:
                    unit = (raw + raw).find(raw, 1)
                    for step in range(unit, length, unit):
                        if length % step == 0:
                            trial = f"{length // step}[{dp[i][i + step]}]"
                            if len(trial) < len(best):
                                best = trial
                    for k in range(i + 1, j):
                        if len(dp[i][k]) + len(dp[k][j]) < len(best):
                            best = dp[i][k] + dp[k][j]
                dp[i][j] = best
        return dp[0][n]
```

## C++ 与 Java 的实现细节

从短到长枚举子串。比较原文、左右两段最短编码的拼接，以及重复单元最短编码的嵌套。只在长度严格变短时替换，防止无收益的编码。含逐字符比较和字符串构造，最坏时间 O(n⁴)，保存编码的空间上界 O(n³)。

### C++

```cpp
class Solution {
public:
    string encode(string s) {
        int n = s.size();
        if (!n) return "";
        vector<vector<string>> dp(n, vector<string>(n + 1));
        for (int len = 1; len <= n; len++)
            for (int i = 0; i + len <= n; i++) {
                int j = i + len;
                string& best = dp[i][j];
                best = s.substr(i, len);
                if (len <= 4) continue;
                for (int d = 1; d < len; d++) {
                    if (dp[i][i + d].size() + dp[i + d][j].size() < best.size())
                        best = dp[i][i + d] + dp[i + d][j];
                    if (len % d || s.compare(i, len - d, s, i + d, len - d) != 0) continue;
                    string alt = to_string(len / d) + "[" + dp[i][i + d] + "]";
                    if (alt.size() < best.size()) best = move(alt);
                }
            }
        return dp[0][n];
    }
};
```

### Java

```java
class Solution {
    public String encode(String s) {
        int n = s.length();
        if (n == 0) return "";
        String[][] dp = new String[n][n + 1];
        for (int len = 1; len <= n; len++)
            for (int i = 0; i + len <= n; i++) {
                int j = i + len;
                String best = s.substring(i, j);
                if (len > 4)
                    for (int d = 1; d < len; d++) {
                        if (dp[i][i + d].length() + dp[i + d][j].length() < best.length())
                            best = dp[i][i + d] + dp[i + d][j];
                        if (len % d != 0 || !s.regionMatches(i, s, i + d, len - d)) continue;
                        String alt = (len / d) + "[" + dp[i][i + d] + "]";
                        if (alt.length() < best.length()) best = alt;
                    }
                dp[i][j] = best;
            }
        return dp[0][n];
    }
}
```

## 本地复核

Python 3 通过 514 项断言、C++ 通过 0 + 15 组、Java 通过 0 + 15 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
