# 212. 单词搜索 II

困难 · 算法 · [原题](https://leetcode.cn/problems/word-search-ii/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../211/README.md) · [下一题](../213/README.md)

从字母网格中找出能按相邻格连成的所有目标单词，一条路径不能重复使用格子。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/word-search-ii/submissions/764039756/) | 65/65 | 390 ms | 98.02% | 20.4 MB | 97.58% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 用前缀树共享搜索路径，找到单词后删除空分支

先排除字母数量不足的单词，再建前缀树。只沿树中存在的下一字符扩展，临时标记当前格。到达词尾就收集并删除结束标记，递归返回时删掉已无目标的分支。

### 为什么成立

任何可行单词的每个前缀都在树中，除非该前缀下的全部目标都已找到。删除空分支不会漏掉未发现的单词。L 是全部词长之和，D 是最长单词长度。

时间复杂度为 `O(L+hw·3ᴰ) 上界`，辅助空间为 `O(L+D)`。

### 边界条件

一个词也可能是更长单词的前缀。命中后只移除词尾标记，仍需继续匹配更长的词。

### Python 3

```python
from collections import Counter


class Solution:
    def findWords(self, board, words):
        h, w = len(board), len(board[0])
        available = Counter(ch for row in board for ch in row)
        root = {}
        for word in words:
            if Counter(word) - available:
                continue
            node = root
            for ch in word:
                node = node.setdefault(ch, {})
            node[None] = word
        out = []

        def walk(i, j, parent):
            ch = board[i][j]
            node = parent.get(ch)
            if node is None:
                return
            word = node.pop(None, None)
            if word is not None:
                out.append(word)
            if node:
                board[i][j] = "#"
                if i:
                    walk(i - 1, j, node)
                if j:
                    walk(i, j - 1, node)
                if i + 1 < h:
                    walk(i + 1, j, node)
                if j + 1 < w:
                    walk(i, j + 1, node)
                board[i][j] = ch
            if not node:
                del parent[ch]

        for i in range(h):
            for j in range(w):
                if board[i][j] in root:
                    walk(i, j, root)
        return out
```

## C++ 与 Java 的实现细节

字典树节点记录尚未输出的单词数。每找到一个词就清空终点标记，并把命中数从路径上扣掉。计数为零的前缀可以整段跳过。设字母总数为 S，最长词长为 L，最坏时间 O(S+mn·3^L)，空间 O(S+L)，搜索后恢复棋盘。

### C++

```cpp
class Solution {
public:
    vector<string> findWords(vector<vector<char>>& board, vector<string>& words) {
        struct Trie {
            int child[26] = {}, remaining = 0, id = -1;
        };
        vector<Trie> trie(1);
        for (int i = 0; i < words.size(); i++) {
            int u = 0;
            for (char c : words[i]) {
                int k = c - 'a';
                if (!trie[u].child[k]) {
                    trie[u].child[k] = trie.size();
                    trie.emplace_back();
                }
                u = trie[u].child[k];
                trie[u].remaining++;
            }
            trie[u].id = i;
        }
        vector<string> out;
        int m = board.size(), n = board[0].size();
        auto dfs = [&](auto&& self, int i, int j, int parent) -> int {
            if (i < 0 || j < 0 || i >= m || j >= n || board[i][j] == '#') return 0;
            char c = board[i][j];
            int u = trie[parent].child[c - 'a'];
            if (!u || !trie[u].remaining) return 0;
            int count = 0;
            if (trie[u].id != -1) {
                out.push_back(words[trie[u].id]);
                trie[u].id = -1;
                count++;
            }
            board[i][j] = '#';
            count += self(self, i - 1, j, u);
            count += self(self, i + 1, j, u);
            count += self(self, i, j - 1, u);
            count += self(self, i, j + 1, u);
            board[i][j] = c;
            trie[u].remaining -= count;
            return count;
        };
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++)
                dfs(dfs, i, j, 0);
        return out;
    }
};
```

### Java

```java
class Solution {
    private static class Node {
        Node[] next = new Node[26];
        int remaining;
        String word;
    }
    private int dfs(char[][] a, int i, int j, Node p, List<String> ans) {
        if (i < 0 || i >= a.length || j < 0 || j >= a[0].length || a[i][j] == '#') return 0;
        char c = a[i][j];
        Node t = p.next[c - 'a'];
        if (t == null || t.remaining == 0) return 0;
        int before = ans.size();
        if (t.word != null) {
            ans.add(t.word);
            t.word = null;
        }
        a[i][j] = '#';
        dfs(a, i - 1, j, t, ans);
        dfs(a, i + 1, j, t, ans);
        dfs(a, i, j - 1, t, ans);
        dfs(a, i, j + 1, t, ans);
        a[i][j] = c;
        int found = ans.size() - before;
        t.remaining -= found;
        return found;
    }
    public List<String> findWords(char[][] board, String[] words) {
        Node root = new Node();
        for (String word : words) {
            Node p = root;
            for (int i = 0; i < word.length(); i++) {
                int k = word.charAt(i) - 'a';
                if (p.next[k] == null) p.next[k] = new Node();
                p = p.next[k];
                p.remaining++;
            }
            p.word = word;
        }
        List<String> ans = new ArrayList<>();
        for (int i = 0; i < board.length; i++)
            for (int j = 0; j < board[0].length; j++)
                dfs(board, i, j, root, ans);
        return ans;
    }
}
```

## 本地复核

Python 3 通过 2 + 64 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
