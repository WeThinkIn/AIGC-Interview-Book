# 438. 找到字符串中所有字母异位词

中等 · 算法 · [原题](https://leetcode.cn/problems/find-all-anagrams-in-a-string/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../437/README.md) · [下一题](../439/README.md)

找出字符串中所有长度等于模式串、且字符可重排成模式串的窗口起点。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/find-all-anagrams-in-a-string/submissions/764027206/) | 66/66 | 22 ms | 94.39% | 19.5 MB | 70.99% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 固定窗口比较字母频次

用两份计数表分别表示模式串和窗口。每加入一个字符，若当前跨度超过模式串长度，就删除恰好离开的字符。两表相等时记录左端点。

### 为什么成立

每次更新只改变进出窗口的两个字符。窗口尚未填满时计数总和不足，无法误报。填满后各字母数量完全一致即为所求。n、m 分别是文本和模式长度。

时间复杂度为 `O(26n + m)`，辅助空间为 `O(26)`。

### 边界条件

起点可能重叠。例如 abab 和 ab 的三个起点都应保留。模式比文本长时直接返回空表。

### Python 3

```python
class Solution:
    def findAnagrams(self, s: str, p: str) -> list[int]:
        k = len(p)
        if len(s) < k:
            return []
        want = [0] * 26
        window = [0] * 26
        for ch in p:
            want[ord(ch) - 97] += 1
        result = []
        for i, ch in enumerate(s):
            window[ord(ch) - 97] += 1
            if i >= k:
                window[ord(s[i - k]) - 97] -= 1
            if window == want:
                result.append(i - k + 1)
        return result
```

## C++ 与 Java 的实现细节

固定窗口长度等于模式长度，右端加入和左端移出时只调整受影响字母的差额。缺额为零就记录起点。时间 O(m+n)，固定字符集空间 O(1)。

### C++

```cpp
class Solution {
public:
    vector<int> findAnagrams(string s, string p) {
        vector<int> ans;
        int diff[26] = {}, left = p.size();
        for (char c : p) diff[c - 'a']++;
        for (int i = 0; i < s.size(); i++) {
            if (diff[s[i] - 'a']-- > 0) --left;
            if (i >= p.size() && ++diff[s[i - p.size()] - 'a'] > 0) left++;
            if (!left) ans.push_back(i + 1 - p.size());
        }
        return ans;
    }
};
```

### Java

```java
class Solution {
    public List<Integer> findAnagrams(String s, String p) {
        List<Integer> ans = new ArrayList<>();
        int[] diff = new int[26];
        int left = p.length();
        for (int i = 0; i < p.length(); i++) diff[p.charAt(i) - 'a']++;
        for (int i = 0; i < s.length(); i++) {
            if (diff[s.charAt(i) - 'a']-- > 0)
                left--;
            if (i >= p.length() && ++diff[s.charAt(i - p.length()) - 'a'] > 0)
                left++;
            if (left == 0)
                ans.add(i + 1 - p.length());
        }
        return ans;
    }
}
```

## 本地复核

Python 3 通过 2 + 45 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
