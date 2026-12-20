# 425. 单词方块

困难 · 算法 · [原题](https://leetcode.cn/problems/word-squares/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../424/README.md) · [下一题](../426/README.md)

列出所有行列对称的单词方块，每个词可以重复选取。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0400-0499/0425.Word%20Squares/README.md)（CC BY-SA 4.0）核对题意和接口。方法签名依据公开资料整理，仍需与会员编辑器的当前模板核对。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](solution.py) | 会员题 · 仅本地 | — | — | — | — | — |
| [C++](solution.cpp) | 会员题 · 仅本地 | — | — | — | — | — |
| [Java](Solution.java) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 前缀索引与逐行回溯

将词按各个前缀分组。填第 k 行时，已填行第 k 列拼出的前缀必须出现在候选词开头。

### 为什么成立

每次扩展恰好满足新增行与既有行的全部对称约束。任何合法方块的下一行都在相应桶中，逐层枚举不会遗漏。

时间复杂度为 `O(nm² + Vm)，n 个长度 m 的词，V 为访问的搜索节点数`，辅助空间为 `O(nm² + m²)，不计输出`。

### 边界条件

首行使用空前缀的桶。允许重复使用单词，无需维护已用集合。

### Python 3

```python
from collections import defaultdict


class Solution:
    def wordSquares(self, words):
        width = len(words[0])
        index = defaultdict(list)
        for w in words:
            for k in range(width):
                index[w[:k]].append(w)
        answers = []
        path = []

        def visit(k):
            if k == width:
                answers.append(path.copy())
                return
            prefix = "".join(w[k] for w in path)
            for word in index.get(prefix, ()):
                path.append(word)
                visit(k + 1)
                path.pop()

        visit(0)
        return answers
```

## C++ 与 Java 的实现细节

按单词前缀建立索引。已经填好 i 行时，第 i 列前 i 个字符就决定下一行必须具备的前缀。只枚举命中该前缀的词，允许单词复用。N 个长 L 的词预处理上界 O(NL²)，回溯最坏有 N^L 种选法，另计每组结果的复制成本。

### C++

```cpp
class Solution {
public:
    vector<vector<string>> wordSquares(vector<string>& words) {
        int n = words[0].size();
        unordered_map<string, vector<int>> by;
        for (int i = 0; i < words.size(); i++)
            for (int len = 0; len < n; len++)
                by[words[i].substr(0, len)].push_back(i);
        vector<vector<string>> out;
        vector<string> path;
        auto dfs = [&](auto&& self) -> void {
            int k = path.size();
            if (k == n) {
                out.push_back(path);
                return;
            }
            string prefix;
            for (auto& s : path)
                prefix += s[k];
            auto p = by.find(prefix);
            if (p == by.end()) return;
            for (int i : p->second) {
                path.push_back(words[i]);
                self(self);
                path.pop_back();
            }
        };
        dfs(dfs);
        return out;
    }
};
```

### Java

```java
class Solution {
    private void dfs(
        int n, Map<String, List<String>> by, List<String> path, List<List<String>> out) {
        int k = path.size();
        if (k == n) {
            out.add(new ArrayList<>(path));
            return;
        }
        StringBuilder pref = new StringBuilder();
        for (String s : path)
            pref.append(s.charAt(k));
        for (String w : by.getOrDefault(pref.toString(), Collections.emptyList())) {
            path.add(w);
            dfs(n, by, path, out);
            path.remove(k);
        }
    }
    public List<List<String>> wordSquares(String[] words) {
        int n = words[0].length();
        Map<String, List<String>> by = new HashMap<>();
        for (String w : words)
            for (int i = 0; i < n; i++)
                by.computeIfAbsent(w.substring(0, i), s -> new ArrayList<>()).add(w);
        List<List<String>> out = new ArrayList<>();
        dfs(n, by, new ArrayList<>(), out);
        return out;
    }
}
```

## 本地复核

Python 3 通过 4 项断言、C++ 通过 0 + 4 组、Java 通过 0 + 4 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
