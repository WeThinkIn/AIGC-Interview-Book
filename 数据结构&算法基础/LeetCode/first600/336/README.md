# 336. 回文对

困难 · 算法 · [原题](https://leetcode.cn/problems/palindrome-pairs/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../335/README.md) · [下一题](../337/README.md)

在一组互不相同的词中，找出按次序拼接后为回文的所有不同下标对。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/palindrome-pairs/submissions/764045101/) | 136/136 | 1469 ms | 98.31% | 31.4 MB | 42.37% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 压缩前缀树匹配短词，前缀函数判断剩余回文

把词存入压缩前缀树。逆读一个长词时，沿途结束的短词都能抵消它的后缀，只需检查未匹配前缀是否回文。用原词、分隔符和反串的前缀函数列出全部回文前缀长度。再翻转所有词处理长词在前的情况。

### 为什么成立

短词在左侧时，回文迫使它逐字匹配右词后缀的逆序，剩余部分必须自身回文，这两个条件也足够。两次搜索按长短关系分工，第二次排除等长即可去重。压缩边的比较与拆分总量受每次插入和查询消耗的字符数约束。

时间复杂度为 `期望 O(S+P)，S 为输入总字符数加单词数，P 为输出对数`，辅助空间为 `O(S)，不计输出`。

### 边界条件

空词可在根节点结束，空前缀也算回文。必须排除自身下标。

### Python 3

```python
class Solution:
    def palindromePairs(self, words):
        def pal_lengths(w):
            t = w + "#" + w[::-1]
            pi = [0] * len(t)
            j = 0
            for i in range(1, len(t)):
                while j and t[i] != t[j]:
                    j = pi[j - 1]
                if t[i] == t[j]:
                    j += 1
                pi[i] = j
            lengths = {0}
            while j:
                lengths.add(j)
                j = pi[j - 1]
            return lengths

        def scan(items, flip):
            edges = [{}]
            ends = [-1]
            for i, w in enumerate(items):
                pos = node = 0
                while pos < len(w):
                    edge = edges[node].get(w[pos])
                    if not edge:
                        break
                    label, start, end, child = edge
                    k = 1
                    while (
                        start + k < end
                        and pos + k < len(w)
                        and label[start + k] == w[pos + k]
                    ):
                        k += 1
                    if start + k < end:
                        mid = len(edges)
                        edges.append({label[start + k]: (label, start + k, end, child)})
                        ends.append(-1)
                        edges[node][w[pos]] = (label, start, start + k, mid)
                        child = mid
                    node = child
                    pos += k
                if pos < len(w):
                    leaf = len(edges)
                    edges.append({})
                    ends.append(i)
                    edges[node][w[pos]] = (w, pos, len(w), leaf)
                else:
                    ends[node] = i
            for i, w in enumerate(items):
                lengths = pal_lengths(w)
                rev = w[::-1]
                node = pos = 0
                while True:
                    j = ends[node]
                    if (
                        j >= 0
                        and j != i
                        and len(w) - pos in lengths
                        and (not flip or pos < len(w))
                    ):
                        output.append([i, j] if flip else [j, i])
                    if pos == len(w):
                        break
                    edge = edges[node].get(rev[pos])
                    if not edge:
                        break
                    label, start, end, child = edge
                    if pos + end - start > len(rev) or not rev.startswith(
                        label[start:end], pos
                    ):
                        break
                    pos += end - start
                    node = child

        output = []
        scan(words, False)
        scan([w[::-1] for w in words], True)
        return output
```

## C++ 与 Java 的实现细节

将各词逆序存入字典树，用 Manacher 算法标记每个词的回文前缀和后缀。查询途中遇到词尾时验证尚未匹配的后缀，全部匹配后直接枚举此前登记的回文前缀。稀疏子边只存实际字母。固定字母表下时间 O(S+P)，辅助空间 O(S+单词数)，S 是总字数，P 是结果对数。

### C++

```cpp
class Solution {
public:
    vector<vector<int>> palindromePairs(vector<string>& words) {
        struct Vertex {
            int edge = 0, sibling = 0, terminal = -1, pal = -1;
            char ch = 0;
        };
        int cap = 1;
        for (auto& w : words)
            cap += w.size();
        vector<Vertex> trie(1);
        trie.reserve(cap);
        vector<pair<int, int>> matches;
        vector<vector<char>> suffix(words.size());
        auto child = [&](int u, char c) {
            int v = trie[u].edge;
            while (v && trie[v].ch != c)
                v = trie[v].sibling;
            return v;
        };
        for (int j = 0; j < words.size(); j++) {
            auto& w = words[j];
            int n = w.size();
            vector<char> pre(n + 1);
            auto& suf = suffix[j];
            suf.resize(n + 1);
            vector<int> rad(2 * n + 1);
            int center = 0, right = 0;
            for (int i = 0; i <= 2 * n; i++) {
                int r = i < right ? min(right - i, rad[2 * center - i]) : 0;
                while (i - r > 0 && i + r < 2 * n &&
                       (((i - r - 1) & 1) == 0 || w[(i - r - 1) / 2] == w[(i + r + 1) / 2]))
                    r++;
                rad[i] = r;
                if (i + r > right) {
                    right = i + r;
                    center = i;
                }
                if (i == r) pre[(i + r) / 2] = 1;
                if (i + r == 2 * n) suf[(i - r) / 2] = 1;
            }
            int u = 0;
            for (int k = n; k >= 0; k--) {
                if (pre[k]) {
                    matches.emplace_back(j, trie[u].pal);
                    trie[u].pal = matches.size() - 1;
                }
                if (!k) break;
                char c = w[k - 1];
                int v = child(u, c);
                if (!v) {
                    v = trie.size();
                    trie.emplace_back();
                    trie[v].sibling = trie[u].edge;
                    trie[v].ch = c;
                    trie[u].edge = v;
                }
                u = v;
            }
            trie[u].terminal = j;
        }
        vector<vector<int>> out;
        for (int i = 0; i < words.size(); i++) {
            int u = 0;
            auto& w = words[i];
            for (int k = 0; k < w.size(); k++) {
                int v = trie[u].terminal;
                if (v >= 0 && suffix[i][k]) out.push_back({i, v});
                u = child(u, w[k]);
                if (!u) break;
            }
            if (!u && !w.empty()) continue;
            for (int p = trie[u].pal; p >= 0; p = matches[p].second)
                if (matches[p].first != i) out.push_back({i, matches[p].first});
        }
        return out;
    }
};
```

### Java

```java
class Solution {
    public List<List<Integer>> palindromePairs(String[] words) {
        int cap = 1;
        for (String w : words)
            cap += w.length();
        int[] edge = new int[cap], next = new int[cap], terminal = new int[cap], pal = new int[cap],
              id = new int[cap + words.length], link = new int[id.length];
        char[] key = new char[cap];
        int count = 0, pairs = 0;
        int[][] suffix = new int[words.length][];
        for (int j = 0; j < words.length; j++) {
            String w = words[j];
            int n = w.length();
            int[] pre = new int[n + 1], suf = new int[n + 1], rad = new int[2 * n + 1];
            suffix[j] = suf;
            int center = 0, right = 0;
            for (int i = 0; i <= 2 * n; i++) {
                int r = i < right ? Math.min(right - i, rad[2 * center - i]) : 0;
                while (i - r > 0 && i + r < 2 * n
                    && (((i - r - 1) & 1) == 0
                        || w.charAt((i - r - 1) / 2) == w.charAt((i + r + 1) / 2)))
                    r++;
                rad[i] = r;
                if (i + r > right) {
                    right = i + r;
                    center = i;
                }
                if (i == r) pre[(i + r) / 2] = 1;
                if (i + r == 2 * n) suf[(i - r) / 2] = 1;
            }
            int u = 0;
            for (int k = n; k >= 0; k--) {
                if (pre[k] != 0) {
                    id[++pairs] = j;
                    link[pairs] = pal[u];
                    pal[u] = pairs;
                }
                if (k == 0) break;
                char c = w.charAt(k - 1);
                int v = edge[u];
                while (v != 0 && key[v] != c)
                    v = next[v];
                if (v == 0) {
                    v = ++count;
                    next[v] = edge[u];
                    key[v] = c;
                    edge[u] = v;
                }
                u = v;
            }
            terminal[u] = j + 1;
        }
        List<List<Integer>> ans = new ArrayList<>();
        for (int i = 0; i < words.length; i++) {
            int u = 0;
            String w = words[i];
            for (int k = 0; k < w.length(); k++) {
                if (terminal[u] != 0 && suffix[i][k] != 0)
                    ans.add(Arrays.asList(i, terminal[u] - 1));
                int v = edge[u];
                while (v != 0 && key[v] != w.charAt(k))
                    v = next[v];
                u = v;
                if (u == 0) break;
            }
            if (u == 0 && !w.isEmpty()) continue;
            for (int p = pal[u]; p != 0; p = link[p])
                if (id[p] != i) ans.add(Arrays.asList(i, id[p]));
        }
        return ans;
    }
}
```

## 本地复核

Python 3 通过 3 + 78 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
