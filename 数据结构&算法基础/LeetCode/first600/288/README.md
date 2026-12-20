# 288. 单词的唯一缩写

中等 · 算法 · [原题](https://leetcode.cn/problems/unique-word-abbreviation/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../287/README.md) · [下一题](../289/README.md)

判断给定词的缩写是否与词典中不同的单词发生冲突。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0200-0299/0288.Unique%20Word%20Abbreviation/README.md)（CC BY-SA 4.0）核对题意和接口。方法签名依据公开资料整理，仍需与会员编辑器的当前模板核对。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](solution.py) | 会员题 · 仅本地 | — | — | — | — | — |
| [C++](solution.cpp) | 会员题 · 仅本地 | — | — | — | — | — |
| [Java](Solution.java) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 每种缩写只保存唯一原词或冲突标记

长度超过二时，用首字母、全长、尾字母作为等价键。每个键只保存第一个词，遇到不同原词后永久改为冲突标记。

### 为什么成立

唯一的情况只有两种，词典没有这个缩写，或者拥有该缩写的不同单词只有查询词本身。任何冲突标记都能直接否定唯一性。

时间复杂度为 `建表 O(L)，查询至多 O(m) 字符比较`，辅助空间为 `O(u) 个缩写记录`。

### 边界条件

重复插入同一词不会产生冲突。一个或两个字符的单词直接按原词区分。

### Python 3

```python
class ValidWordAbbr:
    def _abbr(self, s):
        return s if len(s) <= 2 else (s[0], len(s), s[-1])

    def __init__(self, dictionary):
        self.val = {}
        for w in dictionary:
            k = self._abbr(w)
            if self.val.setdefault(k, w) != w:
                self.val[k] = None

    def isUnique(self, word):
        return self.val.get(self._abbr(word), word) == word
```

## C++ 与 Java 的实现细节

每个缩写保存首次出现的单词。另一个不同单词映射到同一缩写时，将该项标为冲突，重复相同单词不算冲突。预处理耗时与总字符数成正比，单次比较最多读完整个查询词，空间与词典大小成正比。

### C++

```cpp
class ValidWordAbbr {
    unordered_map<string, string> seen;
    string abbr(const string& s) {
        if (s.size() <= 2) return s;
        return s.front() + to_string(s.size() - 2) + s.back();
    }

public:
    ValidWordAbbr(vector<string>& dictionary) {
        for (auto& w : dictionary) {
            auto [it, ok] = seen.emplace(abbr(w), w);
            if (!ok && it->second != w) it->second.clear();
        }
    }
    bool isUnique(string word) {
        auto it = seen.find(abbr(word));
        return it == seen.end() || it->second == word;
    }
};
```

### Java

```java
class ValidWordAbbr {
    private final Map<String, String> seen = new HashMap<>();
    private String abbr(String w) {
        int n = w.length();
        return n <= 2 ? w : w.charAt(0) + Integer.toString(n - 2) + w.charAt(n - 1);
    }
    public ValidWordAbbr(String[] dictionary) {
        for (String w : dictionary)
            seen.merge(abbr(w), w, (a, b) -> a.equals(b) ? a : "");
    }
    public boolean isUnique(String word) {
        String prev = seen.get(abbr(word));
        return prev == null || prev.equals(word);
    }
}
```

## 本地复核

Python 3 通过 1 项断言、C++ 通过 0 + 2 组、Java 通过 0 + 2 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
