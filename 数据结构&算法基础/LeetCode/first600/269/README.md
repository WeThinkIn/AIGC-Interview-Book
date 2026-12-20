# 269. 火星词典

困难 · 算法 · [原题](https://leetcode.cn/problems/alien-dictionary/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../268/README.md) · [下一题](../270/README.md)

由按未知字母序排序的词表恢复一种合法字母顺序，矛盾时返回空串。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0200-0299/0269.Alien%20Dictionary/README.md)（CC BY-SA 4.0）核对题意和接口。方法签名依据公开资料整理，仍需与会员编辑器的当前模板核对。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](solution.py) | 会员题 · 仅本地 | — | — | — | — | — |
| [C++](solution.cpp) | 会员题 · 仅本地 | — | — | — | — | — |
| [Java](Solution.java) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 从第一个不同字母提取有向约束

比较相邻单词，只在首个不同字符间添加先后边。为所有出现的字母计算入度，反复输出无前驱的字母。

### 为什么成立

相邻词的字典序由首个不同位置决定，或由长度决定前缀关系。满足全部相邻约束就满足整张词表，有向环则表示约束不可能同时成立。

时间复杂度为 `O(L+E)，L 为单词总长度，E 为不同约束数`，辅助空间为 `O(V+E)，V 为字符种数，另有单词切片引用`。

### 边界条件

较长词排在自身前缀之前必然非法。重复边只计一次入度，没有比较关系的字母也要输出。

### Python 3

```python
class Solution:
    def alienOrder(self, words):
        g = {c: set() for w in words for c in w}
        deg = {c: 0 for c in g}
        for a, b in zip(words, words[1:]):
            for x, y in zip(a, b):
                if x == y:
                    continue
                if y not in g[x]:
                    g[x].add(y)
                    deg[y] += 1
                break
            else:
                if len(a) > len(b):
                    return ""
        q = [c for c in deg if not deg[c]]
        for x in q:
            for y in g[x]:
                deg[y] -= 1
                if not deg[y]:
                    q.append(y)
        return "".join(q) if len(q) == len(g) else ""
```

## C++ 与 Java 的实现细节

只从相邻单词的首对不同字母提取先后关系。较长单词严格包含下一词作为前缀时直接判错。边按字母去重，拓扑排序后还要核实所有已见字母都已输出。小写字母表下时间 O(总字符数+26²)，空间 O(26²)。

### C++

```cpp
class Solution {
public:
    string alienOrder(vector<string>& words) {
        bool seen[26] = {}, g[26][26] = {};
        int in[26] = {}, count = 0;
        for (auto& w : words)
            for (char c : w)
                seen[c - 'a'] = true;
        for (int i = 1; i < words.size(); i++) {
            auto& a = words[i - 1];
            auto& b = words[i];
            int j = 0;
            while (j < a.size() && j < b.size() && a[j] == b[j])
                j++;
            if (j == b.size() && a.size() > b.size()) return "";
            if (j == a.size() || j == b.size()) continue;
            int x = a[j] - 'a', y = b[j] - 'a';
            if (!g[x][y]) {
                g[x][y] = true;
                in[y]++;
            }
        }
        string q;
        for (int i = 0; i < 26; i++)
            if (seen[i]) {
                count++;
                if (!in[i]) q += 'a' + i;
            }
        for (int h = 0; h < q.size(); h++)
            for (int i = 0; i < 26; i++)
                if (g[q[h] - 'a'][i] && !--in[i]) q += 'a' + i;
        return q.size() == count ? q : "";
    }
};
```

### Java

```java
class Solution {
    public String alienOrder(String[] words) {
        boolean[] seen = new boolean[26];
        boolean[][] g = new boolean[26][26];
        int[] in = new int[26];
        int count = 0;
        for (String w : words)
            for (int i = 0; i < w.length(); i++)
                seen[w.charAt(i) - 'a'] = true;
        for (int i = 1; i < words.length; i++) {
            String a = words[i - 1], b = words[i];
            int j = 0;
            while (j < a.length() && j < b.length() && a.charAt(j) == b.charAt(j))
                j++;
            if (j == b.length() && a.length() > b.length()) return "";
            if (j == a.length() || j == b.length()) continue;
            int x = a.charAt(j) - 'a', y = b.charAt(j) - 'a';
            if (!g[x][y]) {
                g[x][y] = true;
                in[y]++;
            }
        }
        StringBuilder q = new StringBuilder();
        for (int i = 0; i < 26; i++)
            if (seen[i]) {
                count++;
                if (in[i] == 0) q.append((char) ('a' + i));
            }
        for (int h = 0; h < q.length(); h++)
            for (int i = 0; i < 26; i++)
                if (g[q.charAt(h) - 'a'][i] && --in[i] == 0) q.append((char) ('a' + i));
        return q.length() == count ? q.toString() : "";
    }
}
```

## 本地复核

Python 3 通过 5 项断言、C++ 通过 0 + 5 组、Java 通过 0 + 5 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
