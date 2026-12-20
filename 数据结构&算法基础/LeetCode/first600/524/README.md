# 524. 通过删除字母匹配到字典里最长单词

中等 · 算法 · [原题](https://leetcode.cn/problems/longest-word-in-dictionary-through-deleting/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../523/README.md) · [下一题](../525/README.md)

从字典中选出能够由原串删字符得到的最长单词，同长选字典序最小者。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/longest-word-in-dictionary-through-deleting/submissions/764053708/) | 31/31 | 45 ms | 94.64% | 21.2 MB | 5.95% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 按候选优先级剪枝并贪心匹配

只匹配可能改进当前答案的单词。为它建立一个原串迭代器，逐个寻找下一个相同字符。

### 为什么成立

每次取最早的合法位置给后续保留了最多的字符。被跳过的单词即使能匹配也不优于已有结果，或长度已经超过原串。

时间复杂度为 `O(dn)，d 为单词数，n 为原串长度`，辅助空间为 `O(1)`。

### 边界条件

每个候选单独建立迭代器，同一候选的所有字符共享这个迭代器，才能保证匹配顺序。

### Python 3

```python
class Solution:
    def findLongestWord(self, s, dictionary):
        best = ""
        for word in dictionary:
            if (
                len(word) > len(s)
                or len(word) < len(best)
                or (len(word) == len(best) and word >= best)
            ):
                continue
            it = iter(s)
            if all(c in it for c in word):
                best = word
        return best
```

## C++ 与 Java 的实现细节

先按长度和字典序过滤不可能改进答案的词。为原串建立每个位置向后的首个字母下标表，让候选词逐字符跳转。小写字母表下时间 O(26n+候选总长度)，空间 O(26n)，适合候选词很多的情况。

### C++

```cpp
class Solution {
public:
    string findLongestWord(string s, vector<string>& dictionary) {
        int n = s.size();
        vector<array<int, 26>> next(n + 1);
        next[n].fill(n);
        for (int i = n - 1; i >= 0; i--) {
            next[i] = next[i + 1];
            next[i][s[i] - 'a'] = i;
        }
        string best;
        for (auto& w : dictionary) {
            if (w.size() < best.size() || (w.size() == best.size() && w >= best)) continue;
            int i = 0;
            for (char c : w) {
                i = next[i][c - 'a'] + 1;
                if (i > n) break;
            }
            if (i <= n) best = w;
        }
        return best;
    }
};
```

### Java

```java
class Solution {
    public String findLongestWord(String s, List<String> dictionary) {
        int n = s.length();
        int[][] next = new int[n + 1][26];
        Arrays.fill(next[n], n);
        for (int i = n - 1; i >= 0; i--) {
            System.arraycopy(next[i + 1], 0, next[i], 0, 26);
            next[i][s.charAt(i) - 'a'] = i;
        }
        String best = "";
        for (String w : dictionary) {
            if (w.length() < best.length()
                || (w.length() == best.length() && w.compareTo(best) >= 0))
                continue;
            int i = 0;
            for (int j = 0; j < w.length(); j++) {
                i = next[i][w.charAt(j) - 'a'] + 1;
                if (i > n) break;
            }
            if (i <= n) best = w;
        }
        return best;
    }
}
```

## 本地复核

Python 3 通过 2 + 50 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
