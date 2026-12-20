# 87. 扰乱字符串

困难 · 算法 · [原题](https://leetcode.cn/problems/scramble-string/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../86/README.md) · [下一题](../88/README.md)

字符串可以递归分成两段并选择是否交换两段，判断第一串能否变为第二串。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/scramble-string/submissions/764035792/) | 290/290 | 5 ms | 98.75% | 19.9 MB | 75.00% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 按两段起点和长度记忆化搜索

状态用两段起点和公共长度表示。枚举第一段长度 k，同时维护对应正序前缀及交换后后缀的字符计数差。只有计数相等才继续递归。

### 为什么成立

任意扰乱过程的第一步都有一个切分点，且只可能交换或保持两段顺序。这两类分支覆盖所有情况。字符多重集合不会被交换改变，所以计数不等的分支一定失败。

时间复杂度为 `O(n⁴) 上界`，辅助空间为 `O(n³)`。

### 边界条件

字母种类相同还不够，出现次数也要相同。即便次数相同也只是必要条件，仍需检查两段是否分别可行。

### Python 3

```python
from functools import cache


class Solution:
    def isScramble(self, s1: str, s2: str) -> bool:
        if s1 == s2:
            return True
        if sorted(s1) != sorted(s2):
            return False

        @cache
        def possible(i, j, size):
            if s1[i : i + size] == s2[j : j + size]:
                return True
            normal, swapped = [0] * 26, [0] * 26
            for k in range(1, size):
                x = ord(s1[i + k - 1]) - 97
                normal[x] += 1
                swapped[x] += 1
                normal[ord(s2[j + k - 1]) - 97] -= 1
                swapped[ord(s2[j + size - k]) - 97] -= 1
                if (
                    not any(normal)
                    and possible(i, j, k)
                    and possible(i + k, j + k, size - k)
                ):
                    return True
                if (
                    not any(swapped)
                    and possible(i, j + size - k, k)
                    and possible(i + k, j, size - k)
                ):
                    return True
            return False

        return possible(0, 0, len(s1))
```

## C++ 与 Java 的实现细节

以两段起点和公共长度为记忆化状态。先比较完全相同和字符频次，再枚举切分点的保持次序与交换次序两种配对。时间上界 O(n⁴)，空间 O(n³)。

### C++

```cpp
class Solution {
public:
    bool isScramble(string s1, string s2) {
        int n = s1.size();
        if (s1 == s2) return true;
        vector<int8_t> memo(n * n * (n + 1), -1);
        auto dfs = [&](auto&& self, int i, int j, int len) -> bool {
            auto& ans = memo[(i * n + j) * (n + 1) + len];
            if (ans != -1) return ans;
            if (s1.compare(i, len, s2, j, len) == 0) {
                ans = 1;
                return true;
            }
            int diff[26] = {};
            for (int k = 0; k < len; k++) {
                ++diff[s1[i + k] - 'a'];
                --diff[s2[j + k] - 'a'];
            }
            for (int x : diff)
                if (x) {
                    ans = 0;
                    return false;
                }
            for (int k = 1; k < len; k++)
                if ((self(self, i, j, k) && self(self, i + k, j + k, len - k)) ||
                    (self(self, i, j + len - k, k) && self(self, i + k, j, len - k))) {
                    ans = 1;
                    return true;
                }
            ans = 0;
            return false;
        };
        return dfs(dfs, 0, 0, n);
    }
};
```

### Java

```java
class Solution {
    private boolean test(String a, String b, int i, int j, int len, byte[][][] memo) {
        if (memo[i][j][len] != 0)
            return memo[i][j][len] == 1;
        if (a.regionMatches(i, b, j, len)) {
            memo[i][j][len] = 1;
            return true;
        }
        int[] diff = new int[26];
        for (int k = 0; k < len; k++) {
            diff[a.charAt(i + k) - 'a']++;
            diff[b.charAt(j + k) - 'a']--;
        }
        for (int x : diff)
            if (x != 0) {
                memo[i][j][len] = -1;
                return false;
            }
        for (int k = 1; k < len; k++)
            if ((test(a, b, i, j, k, memo) && test(a, b, i + k, j + k, len - k, memo))
                || (test(a, b, i, j + len - k, k, memo)
                    && test(a, b, i + k, j, len - k, memo))) {
                memo[i][j][len] = 1;
                return true;
            }
        memo[i][j][len] = -1;
        return false;
    }

    public boolean isScramble(String s1, String s2) {
        if (s1.equals(s2))
            return true;
        int n = s1.length();
        return test(s1, s2, 0, 0, n, new byte[n][n][n + 1]);
    }
}
```

## 本地复核

Python 3 通过 3 + 32 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
