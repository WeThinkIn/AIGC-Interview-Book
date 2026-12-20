# 140. 单词拆分 II

困难 · 算法 · [原题](https://leetcode.cn/problems/word-break-ii/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../139/README.md) · [下一题](../141/README.md)

将字符串切成一个或多个字典单词，列出所有以空格分隔的合法句子。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/word-break-ii/submissions/764038080/) | 29/29 | 0 ms | 100.00% | 18.9 MB | 100.00% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 把可拆分的后缀句子从右向左拼回来

按位置从后向前维护从该位置到末尾能构造的句子。枚举实际存在的单词长度，只在对应后缀可拆分且当前片段在字典中时拼接。

### 为什么成立

每个合法句子都有唯一的首个单词和余下的句子。末尾空串作为一种空拆法，给最后一个单词提供了终止状态。d 是不同词长数，w 是最大词长，L 是所有缓存句子的总字符数。

时间复杂度为 `O(n·d·w+L)`，辅助空间为 `O(n+L+字典大小)`。

### 边界条件

空后缀与无法拆分的后缀必须区分。前者有一种空解，后者没有任何解。

### Python 3

```python
class Solution:
    def wordBreak(self, s, wordDict):
        words = set(wordDict)
        widths = sorted(set(map(len, words)))
        n = len(s)
        tails = [[] for _ in range(n + 1)]
        tails[n] = [""]
        for i in range(n - 1, -1, -1):
            for length in widths:
                j = i + length
                if j > n:
                    break
                if tails[j] and s[i:j] in words:
                    word = s[i:j]
                    tails[i].extend(
                        word + " " + rest if rest else word for rest in tails[j]
                    )
        return tails[0]
```

## C++ 与 Java 的实现细节

从右向左保存每个后缀的所有合法句子。只尝试字典允许的最长词长之内且余下部分可分割的切点。时间和空间需计入各后缀实际生成的句子总长，最坏随长度指数增长。

### C++

```cpp
class Solution {
public:
    vector<string> wordBreak(string s, vector<string>& wordDict) {
        unordered_set<string> dict(wordDict.begin(), wordDict.end());
        int n = s.size();
        vector<vector<string>> dp(n + 1);
        dp[n] = {""};
        int width = 0;
        for (auto& w : wordDict) width = max(width, (int)w.size());
        for (int i = n - 1; i >= 0; i--)
            for (int j = i + 1; j <= n && j <= i + width; j++) {
                if (dp[j].empty()) continue;
                auto word = s.substr(i, j - i);
                if (!dict.count(word)) continue;
                for (auto& tail : dp[j])
                    dp[i].push_back(tail.empty() ? word : word + " " + tail);
            }
        return dp[0];
    }
};
```

### Java

```java
class Solution {
    public List<String> wordBreak(String s, List<String> wordDict) {
        int n = s.length(), width = 0;
        Set<String> dict = new HashSet<>(wordDict);
        for (String w : wordDict) width = Math.max(width, w.length());
        List<List<String>> dp = new ArrayList<>();
        for (int i = 0; i <= n; i++) dp.add(new ArrayList<>());
        dp.get(n).add("");
        for (int i = n - 1; i >= 0; i--)
            for (int j = i + 1; j <= n && j <= i + width; j++) {
                if (dp.get(j).isEmpty())
                    continue;
                String word = s.substring(i, j);
                if (!dict.contains(word))
                    continue;
                for (String rest : dp.get(j))
                    dp.get(i).add(rest.isEmpty() ? word : word + " " + rest);
            }
        return dp.get(0);
    }
}
```

## 本地复核

Python 3 通过 3 + 64 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
