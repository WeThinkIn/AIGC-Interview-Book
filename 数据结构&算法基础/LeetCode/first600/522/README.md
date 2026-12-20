# 522. 最长特殊序列 II

中等 · 算法 · [原题](https://leetcode.cn/problems/longest-uncommon-subsequence-ii/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../521/README.md) · [下一题](../523/README.md)

在多个字符串中找仅属于一个字符串的最长子序列。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/longest-uncommon-subsequence-ii/submissions/764053585/) | 102/102 | 0 ms | 100.00% | 18.9 MB | 97.87% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 按长度降序检查唯一整串

统计整串频次并按长度从大到小检查。仅出现一次的字符串，只需检查它是否是某个更长串的子序列。匹配时共享一个向前移动的迭代器。

### 为什么成立

若某个子序列只属于一串，包含它的这一整串也不可能是别串的子序列。因此最大解可从完整字符串中选，首个符合条件的候选已经最长。

时间复杂度为 `O(m²L)，m 为串数，L 为最大串长`，辅助空间为 `O(m)`。

### 边界条件

重复整串不能作为答案，但仍然能排除更短候选。互不相同的等长串不会包含对方。

### Python 3

```python
from collections import Counter


class Solution:
    def findLUSlength(self, strs):
        counts = Counter(strs)
        ordered = sorted(counts, key=len, reverse=True)
        for i, s in enumerate(ordered):
            if counts[s] != 1:
                continue
            for j in range(i):
                t = ordered[j]
                if len(t) == len(s):
                    return len(s)
                remaining = iter(t)
                if all(c in remaining for c in s):
                    break
            else:
                return len(s)
        return -1
```

## C++ 与 Java 的实现细节

只检查每个完整候选串。若它已是别的串的子序列，它的所有子序列也被覆盖。逐对用双指针判断，重复串会互相排除。n 个串、最长 L 时，时间 O(n²L)，辅助空间 O(1)。

### C++

```cpp
class Solution {
public:
    int findLUSlength(vector<string>& strs) {
        int best = -1;
        for (int i = 0; i < strs.size(); i++) {
            auto& s = strs[i];
            if ((int)s.size() <= best) continue;
            bool ok = true;
            for (int j = 0; j < strs.size(); j++) {
                if (i == j || strs[j].size() < s.size()) continue;
                int p = 0;
                for (char c : strs[j])
                    if (p < s.size() && c == s[p]) p++;
                if (p == s.size()) {
                    ok = false;
                    break;
                }
            }
            if (ok) best = s.size();
        }
        return best;
    }
};
```

### Java

```java
class Solution {
    public int findLUSlength(String[] strs) {
        int best = -1;
        for (int i = 0; i < strs.length; i++) {
            String s = strs[i];
            if (s.length() <= best) continue;
            boolean ok = true;
            for (int j = 0; j < strs.length; j++) {
                String t = strs[j];
                if (i == j || t.length() < s.length()) continue;
                int p = 0;
                for (int k = 0; k < t.length() && p < s.length(); k++)
                    if (t.charAt(k) == s.charAt(p)) p++;
                if (p == s.length()) {
                    ok = false;
                    break;
                }
            }
            if (ok) best = s.length();
        }
        return best;
    }
}
```

## 本地复核

Python 3 通过 2 + 50 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
