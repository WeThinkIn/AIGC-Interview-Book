# 139. 单词拆分

中等 · 算法 · [原题](https://leetcode.cn/problems/word-break/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../138/README.md) · [下一题](../140/README.md)

判断字符串能否按字典中的词连续切分，允许一个词反复使用。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/word-break/submissions/764030617/) | 50/50 | 0 ms | 100.00% | 19 MB | 82.25% |
| [C++](solution.cpp) | [官网通过](https://leetcode.cn/problems/word-break/submissions/764172351/) | 50/50 | 0 ms | 100.00% | 10.2 MB | 89.49% |
| [Java](Solution.java) | [官网通过](https://leetcode.cn/problems/word-break/submissions/764172394/) | 50/50 | 1 ms | 99.90% | 42.4 MB | 92.30% |

</div>

## 只从可切分前缀尝试可能的词长

把单词放入集合，并将不同词长排序。位置 end 可达，当且仅当存在某个词长 size，使 end−size 可达，且两位置之间的字符串在字典中。

### 为什么成立

每个完整切分都有唯一的最后一个单词。枚举它的长度并检查前缀，恰好覆盖所有最后一步。B 是字典总字符数，m 是词数，d 是不同长度数，L 是最长词长。Python 切片和初次哈希需要读取字符。

时间复杂度为 `期望 O(B + d log d + ndL)`，辅助空间为 `O(n + m + L)`。

### 边界条件

空前缀应当可达。只贪心选最长单词可能把后续切分堵死，例如 cars 配合 car、ca、rs。

### Python 3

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

## C++ 与 Java 的实现细节

按字典最长词长限制分割点，只在前缀可行时查询剩余片段。C++ 的 string_view 避免拷贝词串，Java 使用哈希集合。最大词长 L 时，计入哈希计算的查询时间上界 O(nL²)，另计字典建表。

### C++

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

### Java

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

## 本地复核

Python 3 通过 3 + 45 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
