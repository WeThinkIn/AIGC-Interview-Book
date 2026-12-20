# 395. 至少有 K 个重复字符的最长子串

中等 · 算法 · [原题](https://leetcode.cn/problems/longest-substring-with-at-least-k-repeating-characters/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../394/README.md) · [下一题](../396/README.md)

求最长连续子串长度，使其中每种字符的出现次数都至少为 k。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/longest-substring-with-at-least-k-repeating-characters/submissions/764047454/) | 38/38 | 0 ms | 100.00% | 19 MB | 87.76% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 按出现不足 k 次的字符分治

找到当前字符串里总出现次数小于 k 的任意字母，用它把字符串切成若干段，分段递归并取最大值。找不到这种字母时整段都合法。

### 为什么成立

在当前区间里已不足 k 次的字符，在任一子区间内也不会变多。因此合法解不能跨过该字母，必然完全落在某个分段中。

时间复杂度为 `O(Σ²n)，Σ 至多为 26`，辅助空间为 `O(Σn)，包含递归切片`。

### 边界条件

每一层至少排除一种字母，递归深度由字母表限定。短于 k 的子串直接返回零。

### Python 3

```python
class Solution:
    def longestSubstring(self, s, k):
        def longest(text):
            if len(text) < k:
                return 0
            for c in set(text):
                if text.count(c) < k:
                    return max(longest(part) for part in text.split(c))
            return len(text)

        return longest(s)
```

## C++ 与 Java 的实现细节

分次固定窗口中允许的不同字母数。种类超限就收缩，另记当前至少出现 k 次的字母数。两种计数都达到目标时得到候选。时间 O(26n)，计数表为固定空间。

### C++

```cpp
class Solution {
public:
    int longestSubstring(string s, int k) {
        int n = s.size(), ans = 0;
        for (int target = 1; target <= 26 && target * k <= n; target++) {
            int cnt[26] = {};
            int l = 0, distinct = 0, ok = 0;
            for (int r = 0; r < n; r++) {
                int c = s[r] - 'a';
                if (cnt[c]++ == 0) distinct++;
                if (cnt[c] == k) ok++;
                while (distinct > target) {
                    int d = s[l++] - 'a';
                    if (cnt[d]-- == k) ok--;
                    if (cnt[d] == 0) distinct--;
                }
                if (ok == target) ans = max(ans, r - l + 1);
            }
            if (ans == n) break;
        }
        return ans;
    }
};
```

### Java

```java
class Solution {
    public int longestSubstring(String s, int k) {
        int n = s.length(), ans = 0;
        for (int target = 1; target <= 26 && target * k <= n; target++) {
            int[] cnt = new int[26];
            int l = 0, distinct = 0, ok = 0;
            for (int r = 0; r < n; r++) {
                int c = s.charAt(r) - 'a';
                if (cnt[c]++ == 0) distinct++;
                if (cnt[c] == k) ok++;
                while (distinct > target) {
                    int d = s.charAt(l++) - 'a';
                    if (cnt[d]-- == k) ok--;
                    if (cnt[d] == 0) distinct--;
                }
                if (ok == target) ans = Math.max(ans, r - l + 1);
            }
            if (ans == n) break;
        }
        return ans;
    }
}
```

## 本地复核

Python 3 通过 2 + 75 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
