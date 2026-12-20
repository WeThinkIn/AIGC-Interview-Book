# 291. 单词规律 II

中等 · 算法 · [原题](https://leetcode.cn/problems/word-pattern-ii/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../290/README.md) · [下一题](../292/README.md)

判断模式中的不同字符能否一一映射到非空字符串，按顺序拼成目标串。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0200-0299/0291.Word%20Pattern%20II/README.md)（CC BY-SA 4.0）核对题意和接口。方法签名依据公开资料整理，仍需与会员编辑器的当前模板核对。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](solution.py) | 会员题 · 仅本地 | — | — | — | — | — |
| [C++](solution.cpp) | 会员题 · 仅本地 | — | — | — | — | — |
| [Java](Solution.java) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 双向约束字符映射并为剩余字符预留空间

已有映射必须匹配当前位置。首次出现的字符则尝试不同长度，先为其余字符预留最少空间，再按该字符剩余的出现次数限制上界。

### 为什么成立

每个合法划分都对应一条按字符依次取段的路径。已用字符串集合保证不同字符不能共用同一个片段，长度上界只排除必然放不下的分支。

时间复杂度为 `O((m+n)·2ⁿ) 上界，n 为文本长度，m 为模式长度`，辅助空间为 `O(n+m)`。

### 边界条件

模式和文本必须同时耗尽。失败后撤销两个方向的记录，才能尝试下一种切法。

### Python 3

```python
class Solution:
    def wordPatternMatch(self, pattern, s):
        assigned = {}
        used = set()

        def match(i, j):
            if i == len(pattern):
                return j == len(s)
            if len(s) - j < len(pattern) - i:
                return False
            c = pattern[i]
            if c in assigned:
                v = assigned[c]
                return s.startswith(v, j) and match(i + 1, j + len(v))
            times = pattern.count(c, i)
            budget = (
                len(s)
                - j
                - sum(
                    len(assigned[d]) if d in assigned else 1
                    for d in pattern[i:]
                    if d != c
                )
            )
            for size in range(1, budget // times + 1):
                part = s[j : j + size]
                if part in used:
                    continue
                assigned[c] = part
                used.add(part)
                if match(i + 1, j + size):
                    return True
                used.remove(part)
                del assigned[c]
            return False

        return match(0, 0)
```

## C++ 与 Java 的实现细节

模式字符一旦绑定字符串，后面只能从当前位置匹配这段文字。未绑定时枚举非空前缀，另用集合阻止不同字符绑定同一个字符串，并给后续位置预留长度。长度为 n 的文本最坏有指数级切分，沿一条搜索路径保存 O(n+模式长度) 数据。

### C++

```cpp
class Solution {
public:
    bool wordPatternMatch(string pattern, string s) {
        array<string_view, 26> mapping{};
        unordered_set<string_view> used;
        auto dfs = [&](auto&& self, int i, int j) -> bool {
            if (i == pattern.size()) return j == s.size();
            int end = (int)s.size() - ((int)pattern.size() - i - 1);
            if (j >= end) return false;
            auto& part = mapping[pattern[i] - 'a'];
            if (!part.empty())
                return string_view(s).substr(j, part.size()) == part &&
                       self(self, i + 1, j + part.size());
            for (int k = j + 1; k <= end; k++) {
                string_view t(s.data() + j, k - j);
                if (!used.insert(t).second) continue;
                part = t;
                if (self(self, i + 1, k)) return true;
                part = {};
                used.erase(t);
            }
            return false;
        };
        return dfs(dfs, 0, 0);
    }
};
```

### Java

```java
class Solution {
    private boolean dfs(String pat, String s, int i, int j, String[] map, Set<String> used) {
        if (i == pat.length()) return j == s.length();
        int end = s.length() - (pat.length() - i - 1);
        if (j >= end) return false;
        int c = pat.charAt(i) - 'a';
        if (map[c] != null)
            return s.startsWith(map[c], j) && dfs(pat, s, i + 1, j + map[c].length(), map, used);
        for (int k = j + 1; k <= end; k++) {
            String t = s.substring(j, k);
            if (!used.add(t)) continue;
            map[c] = t;
            if (dfs(pat, s, i + 1, k, map, used)) return true;
            map[c] = null;
            used.remove(t);
        }
        return false;
    }
    public boolean wordPatternMatch(String pattern, String s) {
        return dfs(pattern, s, 0, 0, new String[26], new HashSet<>());
    }
}
```

## 本地复核

Python 3 通过 1860 项断言、C++ 通过 0 + 15 组、Java 通过 0 + 15 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
