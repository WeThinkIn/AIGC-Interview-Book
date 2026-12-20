# 316. 去除重复字母

中等 · 算法 · [原题](https://leetcode.cn/problems/remove-duplicate-letters/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../315/README.md) · [下一题](../317/README.md)

删除重复字母并保持子序列顺序，使每种字母恰出现一次且结果字典序最小。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/remove-duplicate-letters/submissions/764044412/) | 290/290 | 1 ms | 90.53% | 19.1 MB | 62.23% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 用末次出现位置约束单调栈

预先记录每个字母最后一次出现的位置。读到尚未选中的较小字母时，若栈顶更大且以后还能取到，就弹掉它。

### 为什么成立

把更大的栈顶延后可以让更小的当前字母提前，且不会丢掉必需字符。无法弹出时，该位置要么已经较小，要么再删除就会永久失去某个字母。

时间复杂度为 `O(n)`，辅助空间为 `O(Σ)，Σ 为不同字母数`。

### 边界条件

栈中已有当前字母时直接跳过。弹栈的同时要取消已选标记，允许后续重新加入。

### Python 3

```python
class Solution:
    def removeDuplicateLetters(self, s):
        last = {c: i for i, c in enumerate(s)}
        seen = set()
        out = []
        for i, c in enumerate(s):
            if c in seen:
                continue
            while out and out[-1] > c and last[out[-1]] > i:
                seen.remove(out.pop())
            out.append(c)
            seen.add(c)
        return "".join(out)
```

## C++ 与 Java 的实现细节

栈中每个字母最多保留一次。新字母比栈顶小，且栈顶之后还能再取，才弹出栈顶。这样最早发生变化的字母总是变小。时间 O(n)，固定字母表下空间 O(1)。

### C++

```cpp
class Solution {
public:
    string removeDuplicateLetters(string s) {
        int rem[26] = {};
        bool seen[26] = {};
        string ans;
        for (char c : s)
            rem[c - 'a']++;
        for (char c : s) {
            rem[c - 'a']--;
            if (seen[c - 'a']) continue;
            while (!ans.empty() && ans.back() > c && rem[ans.back() - 'a']) {
                seen[ans.back() - 'a'] = false;
                ans.pop_back();
            }
            ans += c;
            seen[c - 'a'] = true;
        }
        return ans;
    }
};
```

### Java

```java
class Solution {
    public String removeDuplicateLetters(String s) {
        int[] rem = new int[26];
        boolean[] seen = new boolean[26];
        char[] stack = new char[26];
        int k = 0;
        for (int i = 0; i < s.length(); i++)
            rem[s.charAt(i) - 'a']++;
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            rem[c - 'a']--;
            if (seen[c - 'a']) continue;
            while (k > 0 && stack[k - 1] > c && rem[stack[k - 1] - 'a'] > 0)
                seen[stack[--k] - 'a'] = false;
            stack[k++] = c;
            seen[c - 'a'] = true;
        }
        return new String(stack, 0, k);
    }
}
```

## 本地复核

Python 3 通过 2 + 75 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
