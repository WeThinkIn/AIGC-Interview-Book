# 211. 添加与搜索单词 - 数据结构设计

中等 · 算法 · [原题](https://leetcode.cn/problems/design-add-and-search-words-data-structure/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../210/README.md) · [下一题](../212/README.md)

设计可增添单词的字典，查询时点号可匹配任意一个字母。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/design-add-and-search-words-data-structure/submissions/764042289/) | 31/31 | 1077 ms | 76.61% | 54.6 MB | 87.03% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 前缀树只在通配符处分支

各单词共享前缀路径，以独立的结束标记保存完整单词。查询普通字母时只沿对应的边走，点号处枚举所有字母边。

### 为什么成立

进入深度 i 的节点时，已走过的字母恰好匹配查询词前 i 位。枚举所有合法后继并在末尾检查结束标记，正好判断是否存在完整匹配。

时间复杂度为 `插入 O(L)，查询 O(V)，V 为实际访问节点数`，辅助空间为 `存储 O(S)，S 为总字符数，单次查询栈 O(L)`。

### 边界条件

结束标记不能当成通配符的候选。较长单词的前缀未必已被单独加入。

### Python 3

```python
class WordDictionary:
    def __init__(self):
        self.root = {}

    def addWord(self, word):
        p = self.root
        for ch in word:
            if ch not in p:
                p[ch] = {}
            p = p[ch]
        p[None] = True

    def search(self, word):
        def match(p, i):
            while i < len(word):
                c = word[i]
                if c == ".":
                    return any(
                        match(child, i + 1)
                        for key, child in p.items()
                        if key is not None
                    )
                p = p.get(c)
                if p is None:
                    return False
                i += 1
            return None in p

        return match(self.root, 0)
```

## C++ 与 Java 的实现细节

用前缀树记录单词结尾。普通字母沿唯一边前进，句点只遍历实际存在的分支。插入长 L 的词需 O(L) 时间，查询至多访问整棵树，递归栈为 O(L)，树的空间与不同前缀数成正比。

### C++

```cpp
class WordDictionary {
    struct Node {
        int next[26] = {};
        bool end = false;
    };
    vector<Node> nodes{Node{}};
    bool matches(int p, const string& word, int i) {
        for (; i < word.size(); i++) {
            if (word[i] == '.') {
                for (int child : nodes[p].next)
                    if (child && matches(child, word, i + 1)) return true;
                return false;
            }
            p = nodes[p].next[word[i] - 'a'];
            if (!p) return false;
        }
        return nodes[p].end;
    }

public:
    void addWord(string word) {
        int p = 0;
        for (char c : word) {
            int k = c - 'a';
            if (!nodes[p].next[k]) {
                nodes[p].next[k] = nodes.size();
                nodes.emplace_back();
            }
            p = nodes[p].next[k];
        }
        nodes[p].end = true;
    }
    bool search(string word) {
        return matches(0, word, 0);
    }
};
```

### Java

```java
class WordDictionary {
    private static class Node {
        Node[] child = new Node[26];
        boolean end;
    }
    private final Node root = new Node();
    public void addWord(String word) {
        Node p = root;
        for (int i = 0; i < word.length(); i++) {
            int k = word.charAt(i) - 'a';
            if (p.child[k] == null) p.child[k] = new Node();
            p = p.child[k];
        }
        p.end = true;
    }
    private boolean matches(Node p, String word, int i) {
        for (; i < word.length(); i++) {
            char c = word.charAt(i);
            if (c == '.') {
                for (Node t : p.child)
                    if (t != null && matches(t, word, i + 1)) return true;
                return false;
            }
            p = p.child[c - 'a'];
            if (p == null) return false;
        }
        return p.end;
    }
    public boolean search(String word) {
        return matches(root, word, 0);
    }
}
```

## 本地复核

Python 3 通过 1 + 100 组、C++ 通过 1 + 3 组、Java 通过 1 + 3 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
