# 208. 实现 Trie (前缀树)

中等 · 算法 · [原题](https://leetcode.cn/problems/implement-trie-prefix-tree/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../207/README.md) · [下一题](../209/README.md)

实现单词插入、完整单词查找和前缀查找。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/implement-trie-prefix-tree/submissions/764029129/) | 17/17 | 27 ms | 97.81% | 31.1 MB | 92.86% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 在前缀树路径末尾单独标记完整单词

用嵌套字典表示字符边。插入时只创建缺失的边，到单词末尾写入专用的 None 标记。两种查询共用遍历函数，完整单词查找还需检查结束标记。

### 为什么成立

同一前缀在树中只有一条路径。路径存在就能证明有已插入单词以该前缀开始，结束标记则额外证明路径本身就是完整单词。L 为本次查询长度，P 为不同前缀数。

时间复杂度为 `每次期望 O(L)`，辅助空间为 `O(P) 持久空间`。

### 边界条件

插入 apple 后，app 是有效前缀，但要再插入 app 才应判定它是一个完整单词。查询失败时不应创建新路径。

### Python 3

```python
class Trie:
    def __init__(self):
        self.root = {}

    def insert(self, word: str) -> None:
        node = self.root
        for c in word:
            if c not in node:
                node[c] = {}
            node = node[c]
        node[None] = True

    def _walk(self, prefix):
        node = self.root
        for c in prefix:
            if c not in node:
                return None
            node = node[c]
        return node

    def search(self, word: str) -> bool:
        node = self._walk(word)
        return node is not None and None in node

    def startsWith(self, prefix: str) -> bool:
        return self._walk(prefix) is not None
```

## C++ 与 Java 的实现细节

每个节点保存 26 条小写字母转移和独立的词尾标记。完整匹配必须落在词尾，前缀查询只要求路径存在。单次操作时间 O(L)，总空间与不同前缀数量成正比。

### C++

```cpp
class Trie {
    struct Entry {
        array<int, 26> child{};
        bool terminal = false;
    };
    vector<Entry> nodes;
    int lookup(const string& s) const {
        int p = 0;
        for (char c : s) {
            p = nodes[p].child[c - 'a'];
            if (!p) return -1;
        }
        return p;
    }

public:
    Trie() : nodes(1) {}
    void insert(string word) {
        int p = 0;
        for (char c : word) {
            int id = c - 'a';
            if (!nodes[p].child[id]) {
                nodes[p].child[id] = nodes.size();
                nodes.emplace_back();
            }
            p = nodes[p].child[id];
        }
        nodes[p].terminal = true;
    }
    bool search(string word) {
        int p = lookup(word);
        return p >= 0 && nodes[p].terminal;
    }
    bool startsWith(string prefix) { return lookup(prefix) >= 0; }
};
```

### Java

```java
class Trie {
    private Trie[] child = new Trie[26];
    private boolean terminal;
    public Trie() {}
    public void insert(String word) {
        Trie p = this;
        for (int i = 0; i < word.length(); i++) {
            int c = word.charAt(i) - 'a';
            if (p.child[c] == null)
                p.child[c] = new Trie();
            p = p.child[c];
        }
        p.terminal = true;
    }
    private Trie lookup(String s) {
        Trie p = this;
        for (int i = 0; i < s.length() && p != null; i++) p = p.child[s.charAt(i) - 'a'];
        return p;
    }
    public boolean search(String word) {
        Trie p = lookup(word);
        return p != null && p.terminal;
    }
    public boolean startsWith(String prefix) {
        return lookup(prefix) != null;
    }
}
```

## 本地复核

Python 3 通过 1 + 45 组、C++ 通过 1 + 3 组、Java 通过 1 + 3 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
