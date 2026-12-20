# 139. 单词拆分

Hot 100 · 第 86 题 · 动态规划

中等 · 算法 · [原题](https://leetcode.cn/problems/word-break/) · [Hot 100 目录](../README.md) · [验证记录](verification.json) · [上一题](../322/README.md) · [下一题](../300/README.md)

判断能否把整个字符串切成若干个字典中的单词。

**数据范围与要求**　原串长 1 到 300。字典含 1 到 1,000 个互异的单词，每个长 1 到 20。输入只用小写英文字母，同一单词可重复使用。

Python 3 本次推荐[基础解](main.py)。时间击败率最高，内存击败率也不低于其他版本。

C++ 本次推荐[基础解](solution.cpp)。时间击败率并列最高，按内存击败率选出。

Java 本次推荐[基础解](Solution.java)。时间击败率最高，内存击败率也不低于其他版本。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3 · 基础解](main.py) | [官网通过](https://leetcode.cn/problems/word-break/submissions/764030617/) | 50/50 | 0 ms | 100.00% | 19 MB | 82.25% |
| [Python 3 · 对照解](variant.py) | [官网通过](https://leetcode.cn/problems/word-break/submissions/764234713/) | 50/50 | 1 ms | 80.16% | 19.8 MB | 5.11% |
| [C++ · 基础解](solution.cpp) | [官网通过](https://leetcode.cn/problems/word-break/submissions/764172351/) | 50/50 | 0 ms | 100.00% | 10.2 MB | 89.49% |
| [C++ · 对照解](alternative.cpp) | [官网通过](https://leetcode.cn/problems/word-break/submissions/764234743/) | 50/50 | 0 ms | 100.00% | 13.1 MB | 62.22% |
| [Java · 基础解](Solution.java) | [官网通过](https://leetcode.cn/problems/word-break/submissions/764172394/) | 50/50 | 1 ms | 99.90% | 42.4 MB | 92.30% |
| [Java · 对照解](Alternative.java) | [官网通过](https://leetcode.cn/problems/word-break/submissions/764234769/) | 50/50 | 2 ms | 90.39% | 43.3 MB | 74.12% |

</div>

## 只从可切分前缀尝试可能的词长

把单词放入集合，并将不同词长排序。位置 end 可达，当且仅当存在某个词长 size，使 end−size 可达，且两位置之间的字符串在字典中。

### 手推一例

输入为 `s = "cars"`，`wordDict = ["car","ca","rs"]`。

输出 `true`。

前缀 car 可以单独成词，但接下来的 s 无法拆分。若保留更短的可达前缀 ca，余下的 rs 正好也在字典里。只取最长匹配会漏解。

### 为什么成立

每个完整切分都有唯一的最后一个单词。枚举它的长度并检查前缀，恰好覆盖所有最后一步。B 是字典总字符数，m 是词数，d 是不同长度数，L 是最长词长。Python 切片和初次哈希需要读取字符。

时间复杂度为 `期望 O(B + d log d + ndL)`，辅助空间为 `O(n + m + L)`。

### 边界条件

空前缀应当可达。只贪心选最长单词可能把后续切分堵死，例如 cars 配合 car、ca、rs。

### 如何选解法

从每个可达前缀出发，沿字典树逐字检查可以在首次失配时停止，无需为每个候选单词创建子串。若字典较小且单词长度种类很少，按长度枚举切点并查集合通常更简洁。构造字典树的额外成本也应计入单次查询。

### Python 3 · 基础解

```python
class Solution:
    def wordBreak(self, s, wordDict):
        words = set(wordDict)
        lengths = sorted({len(w) for w in words})
        reachable = bytearray(len(s) + 1)
        reachable[0] = 1
        for end in range(1, len(s) + 1):
            for size in lengths:
                start = end - size
                if start < 0:
                    break
                if reachable[start] and s[start:end] in words:
                    reachable[end] = 1
                    break
        return bool(reachable[-1])
```

## Python 3 · 从可达前缀出发沿字典树匹配

先把字典建成前缀树。从每个可拆分的位置向右匹配，遇到一个完整词就标记下一个可达位置。当前分支不存在时，任何更长的词也不会匹配，立刻结束本轮。设词典总字符数为 S、最长词长度为 L，字母表固定时，时间 O(S+nL)，辅助空间 O(S+n)。

### Python 3 · 对照解

```python
class Solution:
    def wordBreak(self, s, wordDict):
        root = {}
        for word in wordDict:
            node = root
            for ch in word:
                node = node.setdefault(ch, {})
            node[None] = True
        possible = bytearray(len(s) + 1)
        possible[0] = 1
        for i in range(len(s)):
            if not possible[i]:
                continue
            node = root
            for j in range(i, len(s)):
                node = node.get(s[j])
                if node is None:
                    break
                if None in node:
                    if j + 1 == len(s):
                        return True
                    possible[j + 1] = 1
        return bool(possible[-1])
```

## C++ 与 Java 的实现细节

用最大词长 L 限制每个前缀终点要检查的切分位置，只在左侧可行时查询右侧子串。设字符串长 n，字典有 d 个词共 S 个字符。C++ 通过 string_view 避免复制，Java 会构造临时子串。计算哈希仍要读取各字符，每个终点最多读取 1+2+⋯+L 个字符。含字典建表的期望时间 O(S+nL²)，辅助空间 O(n+d+L)。

### C++ · 基础解

```cpp
class Solution {
public:
    bool wordBreak(string s, vector<string>& wordDict) {
        unordered_set<string_view> words;
        int longest = 0;
        for (auto& w : wordDict) {
            words.insert(w);
            longest = max(longest, (int)w.size());
        }
        vector<char> ok(s.size() + 1);
        ok[0] = 1;
        string_view text(s);
        for (int i = 1; i <= s.size(); i++) {
            for (int j = i - 1; j >= max(0, i - longest); j--)
                if (ok[j] && words.count(text.substr(j, i - j))) {
                    ok[i] = 1;
                    break;
                }
        }
        return ok.back();
    }
};
```

## C++ · 从可达前缀出发沿字典树匹配

先把字典建成前缀树。从每个可拆分的位置向右匹配，遇到一个完整词就标记下一个可达位置。当前分支不存在时，任何更长的词也不会匹配，立刻结束本轮。设词典总字符数为 S、最长词长度为 L，字母表固定时，时间 O(S+nL)，辅助空间 O(S+n)。

### C++ · 对照解

```cpp
class Solution {
public:
    bool wordBreak(string s, vector<string>& wordDict) {
        struct Node {
            int next[26]{};
            bool word = false;
        };
        vector<Node> trie(1);
        for (const string& w : wordDict) {
            int p = 0;
            for (char c : w) {
                int i = c - 'a';
                if (!trie[p].next[i]) {
                    trie[p].next[i] = trie.size();
                    trie.emplace_back();
                }
                p = trie[p].next[i];
            }
            trie[p].word = true;
        }
        vector<char> ok(s.size() + 1);
        ok[0] = 1;
        for (int i = 0; i < s.size(); i++)
            if (ok[i]) {
                int p = 0;
                for (int j = i; j < s.size(); j++) {
                    p = trie[p].next[s[j] - 'a'];
                    if (!p) break;
                    if (trie[p].word) ok[j + 1] = 1;
                }
                if (ok.back()) return true;
            }
        return ok.back();
    }
};
```

## Java 实现

### Java · 基础解

```java
class Solution {
    public boolean wordBreak(String s, List<String> wordDict) {
        Set<String> words = new HashSet<>(wordDict);
        int longest = 0;
        for (String w : wordDict) longest = Math.max(longest, w.length());
        boolean[] ok = new boolean[s.length() + 1];
        ok[0] = true;
        for (int i = 1; i <= s.length(); i++)
            for (int j = i - 1; j >= Math.max(0, i - longest); j--)
                if (ok[j] && words.contains(s.substring(j, i))) {
                    ok[i] = true;
                    break;
                }
        return ok[s.length()];
    }
}
```

## Java · 从可达前缀出发沿字典树匹配

先把字典建成前缀树。从每个可拆分的位置向右匹配，遇到一个完整词就标记下一个可达位置。当前分支不存在时，任何更长的词也不会匹配，立刻结束本轮。设词典总字符数为 S、最长词长度为 L，字母表固定时，时间 O(S+nL)，辅助空间 O(S+n)。

### Java · 对照解

```java
class Solution {
    private static class Branch {
        Branch[] next = new Branch[26];
        boolean word;
    }
    public boolean wordBreak(String s, List<String> wordDict) {
        Branch root = new Branch();
        for (String w : wordDict) {
            Branch p = root;
            for (int i = 0; i < w.length(); i++) {
                int c = w.charAt(i) - 'a';
                if (p.next[c] == null) p.next[c] = new Branch();
                p = p.next[c];
            }
            p.word = true;
        }
        int n = s.length();
        boolean[] ok = new boolean[n + 1];
        ok[0] = true;
        for (int i = 0; i < n; i++)
            if (ok[i]) {
                Branch p = root;
                for (int j = i; j < n; j++) {
                    p = p.next[s.charAt(j) - 'a'];
                    if (p == null) break;
                    if (p.word) ok[j + 1] = true;
                }
                if (ok[n]) return true;
            }
        return ok[n];
    }
}
```

## 本地复核

Python 3 · 基础解 通过 3 + 45 组、Python 3 · 对照解 通过 3 + 45 组、C++ · 基础解 通过 3 + 9 组、C++ · 对照解 通过 3 + 9 组、Java · 基础解 通过 3 + 9 组、Java · 对照解 通过 3 + 9 组。

另用[手推例子](../examples.json)和边界输入逐版复核，这些检查单独统计。

本题另有 2,040 组输入用于[专项测试](../check_domains.py)。在 Hot 100 目录运行 `python3 -B check_domains.py --only 139` 可复测本题所有版本。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
