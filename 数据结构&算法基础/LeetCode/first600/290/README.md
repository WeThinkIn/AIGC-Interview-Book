# 290. 单词规律

简单 · 算法 · [原题](https://leetcode.cn/problems/word-pattern/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../289/README.md) · [下一题](../291/README.md)

判断模式中的字母和句子中的单词能否一一对应。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/word-pattern/submissions/764043691/) | 45/45 | 0 ms | 100.00% | 18.9 MB | 100.00% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 用不同配对数判断双射

分词后先检查数量，再比较不同字母数、不同单词数和对应位置组成的不同配对数。

### 为什么成立

每个字母至少参与一个配对，配对数等于字母数说明每个字母只能对应一个词。再要求与单词数相同，便可保证反向也唯一。

时间复杂度为 `平均 O(n+m)，n、m 为两串长度`，辅助空间为 `O(n+m)`。

### 边界条件

必须先检查长度。直接用 zip 配对会丢掉较长一方的尾部。

### Python 3

```python
class Solution:
    def wordPattern(self, pattern, s):
        words = s.split()
        if len(words) != len(pattern):
            return False
        return len(set(pattern)) == len(set(words)) == len(set(zip(pattern, words)))
```

## C++ 与 Java 的实现细节

用字母和单词的上次出现位置检验一一对应，初值均为零。逐个切词并检查长度是否一致。期望时间 O(句子长度+模式长度)，哈希表保存不同单词。

### C++

```cpp
class Solution {
public:
    bool wordPattern(string pattern, string s) {
        int pos[26] = {};
        unordered_map<string_view, int> prev;
        size_t start = 0;
        for (int i = 0; i < pattern.size(); i++) {
            if (start >= s.size()) return false;
            auto end = s.find(' ', start);
            if (end == string::npos) end = s.size();
            string_view word(s.data() + start, end - start);
            int& a = pos[pattern[i] - 'a'];
            int& b = prev[word];
            if (a != b) return false;
            a = b = i + 1;
            start = end + 1;
        }
        return start > s.size();
    }
};
```

### Java

```java
class Solution {
    public boolean wordPattern(String pattern, String s) {
        int[] pos = new int[26];
        Map<String, Integer> prev = new HashMap<>();
        int start = 0;
        for (int i = 0; i < pattern.length(); i++) {
            if (start >= s.length()) return false;
            int end = s.indexOf(' ', start);
            if (end < 0) end = s.length();
            String word = s.substring(start, end);
            int k = pattern.charAt(i) - 'a';
            if (pos[k] != prev.getOrDefault(word, 0)) return false;
            pos[k] = i + 1;
            prev.put(word, i + 1);
            start = end + 1;
        }
        return start > s.length();
    }
}
```

## 本地复核

Python 3 通过 3 + 100 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
