# 208. 实现 Trie (前缀树)

Hot 100 · 第 54 题 · 图论

中等 · 算法 · [原题](https://leetcode.cn/problems/implement-trie-prefix-tree/) · [Hot 100 目录](../README.md) · [验证记录](verification.json) · [上一题](../207/README.md) · [下一题](../46/README.md)

实现单词插入、完整单词查找和前缀查找。

**数据范围与要求**　每个单词或前缀由 1 到 2,000 个小写英文字母组成。插入、查词、查前缀共不超过 30,000 次。存在前缀不代表已经插入相应的完整单词。

Python 3 本次推荐[基础解](main.py)。时间击败率最高，内存击败率也不低于其他版本。

C++ 本次推荐[基础解](solution.cpp)。与内存击败率最高的版本相比，时间击败率高 0.26 个百分点，内存击败率低 2.38 个百分点。若优先内存，可看[对照解](alternative.cpp)。

Java 本次推荐[第四解](Focused.java)。时间击败率最高，内存击败率也不低于其他版本。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3 · 基础解](main.py) | [官网通过](https://leetcode.cn/problems/implement-trie-prefix-tree/submissions/764029129/) | 17/17 | 27 ms | 97.81% | 31.1 MB | 92.86% |
| [Python 3 · 对照解](variant.py) | [官网通过](https://leetcode.cn/problems/implement-trie-prefix-tree/submissions/764235492/) | 17/17 | 39 ms | 85.43% | 32.3 MB | 82.50% |
| [C++ · 基础解](solution.cpp) | [官网通过](https://leetcode.cn/problems/implement-trie-prefix-tree/submissions/764173321/) | 17/17 | 14 ms | 97.65% | 43.2 MB | 96.59% |
| [C++ · 对照解](alternative.cpp) | [官网通过](https://leetcode.cn/problems/implement-trie-prefix-tree/submissions/764235521/) | 17/17 | 15 ms | 97.38% | 29.5 MB | 98.97% |
| [Java · 基础解](Solution.java) | [官网通过](https://leetcode.cn/problems/implement-trie-prefix-tree/submissions/764173359/) | 17/17 | 32 ms | 43.09% | 60.8 MB | 60.05% |
| [Java · 对照解](Alternative.java) | [官网通过](https://leetcode.cn/problems/implement-trie-prefix-tree/submissions/764235543/) | 17/17 | 34 ms | 23.66% | 59.4 MB | 96.81% |
| [Java · 第三解](Extended.java) | [官网通过](https://leetcode.cn/problems/implement-trie-prefix-tree/submissions/764237625/) | 17/17 | 32 ms | 43.42% | 54.1 MB | 97.55% |
| [Java · 第四解](Focused.java) | [官网通过](https://leetcode.cn/problems/implement-trie-prefix-tree/submissions/764238105/) | 17/17 | 31 ms | 60.25% | 53.8 MB | 97.93% |

</div>

## 在前缀树路径末尾单独标记完整单词

用嵌套字典表示字符边。插入时只创建缺失的边，到单词末尾写入专用的 None 标记。两种查询共用遍历函数，完整单词查找还需检查结束标记。

### 手推一例

输入为 `操作 = ["Trie","insert","startsWith","search","insert","search"]`，`参数 = [[],["cat"],["ca"],["ca"],["ca"],["ca"]]`。

逐步返回值（含构造操作） `[null,null,true,false,null,true]`。

插入 cat 后，路径 c → a 已经存在，所以前缀查询成功。但 a 尚未标记为单词结尾，完整查询失败。插入 ca 后，给已有的 a 补上结尾标记即可。

### 为什么成立

同一前缀在树中只有一条路径。路径存在就能证明有已插入单词以该前缀开始，结束标记则额外证明路径本身就是完整单词。L 为本次查询长度，P 为不同前缀数。

时间复杂度为 `每次期望 O(L)`，辅助空间为 `O(P) 持久空间`。

### 边界条件

插入 apple 后，app 是有效前缀，但要再插入 app 才应判定它是一个完整单词。查询失败时不应创建新路径。

### 如何选解法

若节点常有很多分支，固定 26 个槽可以直接按字母定位。若大多数节点只有一个孩子，延迟分配子表、用同级链表或把单分支压成一段，都有机会降低存储开销。压缩路径时要区分前缀可以停在边中间，完整单词必须落在一个有结束标记的位置。

### Python 3 · 基础解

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

## Python 3 · 把单词结束标记独立存放在节点上

每个节点只保存实际存在的孩子和一个布尔标记。在沿路径查找完毕时，前缀查询只要求找到节点，完整单词查询还要检查结束标记。使用插槽限制节点属性，避免额外的实例字典。长度为 L 的单词平均操作时间 O(L)，总空间 O(P)，P 为不同前缀数。

### Python 3 · 对照解

```python
class Trie:
    __slots__ = ("children", "terminal")

    def __init__(self):
        self.children = {}
        self.terminal = False

    def insert(self, word):
        node = self
        for ch in word:
            nxt = node.children.get(ch)
            if nxt is None:
                nxt = node.children[ch] = Trie()
            node = nxt
        node.terminal = True

    def _find(self, text):
        node = self
        for ch in text:
            node = node.children.get(ch)
            if node is None:
                break
        return node

    def search(self, word):
        node = self._find(word)
        return node is not None and node.terminal

    def startsWith(self, prefix):
        return self._find(prefix) is not None
```

## C++ 与 Java 的实现细节

每个节点保存 26 条小写字母转移和独立的词尾标记。完整匹配必须落在词尾，前缀查询只要求路径存在。单次操作时间 O(L)，总空间与不同前缀数量成正比。

### C++ · 基础解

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

## C++ · 把稀疏的子节点存成同级链表

每个节点仅记录第一个孩子和下一个同级节点。查找某个字符时至多扫描 26 个孩子，相比每个节点分配 26 个下标，长且分叉少的路径能节省空间。每次操作摊还时间 O(σL)，其中 σ 为 26，L 为字符串长度。总空间 O(P)，P 为不同前缀数。

### C++ · 对照解

```cpp
class Trie {
    struct Node {
        int first = 0, next = 0;
        char ch = 0;
        bool terminal = false;
    };
    vector<Node> nodes;
    int child(int p, char c) const {
        int id = nodes[p].first;
        while (id && nodes[id].ch != c)
            id = nodes[id].next;
        return id;
    }
    int find(const string& s) const {
        int p = 0;
        for (char c : s) {
            p = child(p, c);
            if (!p) return -1;
        }
        return p;
    }

public:
    Trie() : nodes(1) {}
    void insert(string word) {
        int p = 0;
        for (char c : word) {
            int x = child(p, c);
            if (!x) {
                x = nodes.size();
                nodes.push_back({0, nodes[p].first, c, false});
                nodes[p].first = x;
            }
            p = x;
        }
        nodes[p].terminal = true;
    }
    bool search(string word) {
        int p = find(word);
        return p >= 0 && nodes[p].terminal;
    }
    bool startsWith(string prefix) {
        return find(prefix) >= 0;
    }
};
```

## Java 实现

### Java · 基础解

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

## Java · 按需分配孩子数组并保存终点

只有第一次从一个节点向下扩展时才分配 26 个孩子槽位，末端节点因此可以不分配空数组。查找时一旦遇到缺失的边就停止，完整单词查询须额外检查终止标志。长度 L 的字符串读写时间 O(L)，总节点数为 N 时占用 O(N) 空间，字母表大小固定。

### Java · 对照解

```java
class Trie {
    private Trie[] edges;
    private boolean wordEnd;
    public Trie() {}
    public void insert(String word) {
        Trie node = this;
        for (int i = 0; i < word.length(); ++i) {
            int c = word.charAt(i) - 'a';
            if (node.edges == null) node.edges = new Trie[26];
            if (node.edges[c] == null) node.edges[c] = new Trie();
            node = node.edges[c];
        }
        node.wordEnd = true;
    }
    private boolean matches(String word, boolean exact) {
        Trie node = this;
        for (int i = 0; i < word.length(); i++) {
            if (node.edges == null) return false;
            node = node.edges[word.charAt(i) - 'a'];
            if (node == null) return false;
        }
        return !exact || node.wordEnd;
    }
    public boolean search(String word) {
        return matches(word, true);
    }
    public boolean startsWith(String prefix) {
        return matches(prefix, false);
    }
}
```

## Java · 压缩没有分叉的公共前缀

把连续且不分叉的字符合并在一条边上。每个节点保存一个已插入的字符串引用和它所代表前缀的终点，父节点的终点就是这条边的起点。插入时沿边逐字比较，只有在字符分歧或新单词提前结束时才分裂边。查询前缀可以停在边中间，完整单词则必须恰好在终点且有结束标记。设单次输入长 L，已插入的不同单词有 W 个、总长为 S，字母表大小为 σ。固定字母表时单次时间 O(L)，总空间 O(S+σW)。原字符串被引用，分裂时不会复制整段单词。

### Java · 第三解

```java
class Trie {
    private Trie[] children;
    private String sample;
    private int end;
    private boolean terminal;
    public Trie() {}
    private Trie(String s, int e, boolean word) {
        sample = s;
        end = e;
        terminal = word;
    }
    public void insert(String word) {
        Trie p = this;
        int n = word.length();
        while (p.end < n) {
            int first = word.charAt(p.end) - 'a';
            if (p.children == null) p.children = new Trie[26];
            Trie child = p.children[first];
            if (child == null) {
                p.children[first] = new Trie(word, n, true);
                return;
            }
            int j = p.end + 1, limit = Math.min(n, child.end);
            while (j < limit && word.charAt(j) == child.sample.charAt(j))
                ++j;
            if (j == child.end) {
                p = child;
                continue;
            }
            Trie fork = new Trie(word, j, j == n);
            fork.children = new Trie[26];
            fork.children[child.sample.charAt(j) - 'a'] = child;
            if (j < n) fork.children[word.charAt(j) - 'a'] = new Trie(word, n, true);
            p.children[first] = fork;
            return;
        }
        p.terminal = true;
    }
    private boolean find(String s, boolean prefix) {
        int n = s.length();
        Trie p = this;
        while (p.end < n) {
            if (p.children == null) return false;
            int i = p.end;
            p = p.children[s.charAt(i) - 'a'];
            if (p == null) return false;
            int len = Math.min(p.end, n) - i - 1;
            if (!s.regionMatches(i + 1, p.sample, i + 1, len)) return false;
        }
        return prefix || p.end == n && p.terminal;
    }
    public boolean search(String word) {
        return find(word, false);
    }
    public boolean startsWith(String prefix) {
        return find(prefix, true);
    }
}
```

## Java · 让尚未分叉的叶子直接保存完整单词

每个内节点的前 26 个位置对应字母，第 27 个位置标记有单词到此结束。首次遇到空位，就把完整单词引用作为叶子存入。两个不同单词挤在同一位置时，只把它们的公共部分向下展开，到首个不同字符为止。若一词恰好是另一词的前缀，较短的词进入结束位置。查询落到叶子时，检查完整相等或前缀匹配。设输入长 L、已插入不同单词的总长 S、内节点数 B、字母表大小 σ。一次查询 O(L)，一次插入最坏 O(σL)，本题 σ 固定为 26。包含单词引用所保留的字符在内，总空间 O(S+σB)。独有的长后缀不再逐字分配节点。

### Java · 第四解

```java
class Trie {
    private static final int END = 26;
    private final Object[] root = new Object[27];

    public Trie() {}

    public void insert(String word) {
        Object[] node = root;
        int n = word.length();
        for (int i = 0; i < n; ++i) {
            int slot = word.charAt(i) - 'a';
            Object old = node[slot];
            if (old == null) {
                node[slot] = word;
                return;
            }
            if (old instanceof String) {
                String other = (String) old;
                if (word.equals(other)) return;
                // Split a leaf only as far as the first different letter.
                int j = i + 1;
                while (true) {
                    Object[] fork = new Object[27];
                    node[slot] = fork;
                    int a = j == other.length() ? END : other.charAt(j) - 'a';
                    int b = j == n ? END : word.charAt(j) - 'a';
                    if (a != b) {
                        fork[a] = other;
                        fork[b] = word;
                        return;
                    }
                    node = fork;
                    slot = a;
                    ++j;
                }
            }
            node = (Object[]) old;
        }
        node[END] = word;
    }

    private boolean find(String key, boolean prefix) {
        Object[] node = root;
        for (int i = 0; i < key.length(); ++i) {
            Object next = node[key.charAt(i) - 'a'];
            if (next == null) return false;
            if (next instanceof String) {
                String word = (String) next;
                return prefix ? word.startsWith(key) : word.equals(key);
            }
            node = (Object[]) next;
        }
        return prefix || node[END] != null;
    }

    public boolean search(String word) {
        return find(word, false);
    }
    public boolean startsWith(String prefix) {
        return find(prefix, true);
    }
}
```

## 本地复核

Python 3 · 基础解 通过 1 + 45 组、Python 3 · 对照解 通过 1 + 45 组、C++ · 基础解 通过 1 + 3 组、C++ · 对照解 通过 1 + 3 组、Java · 基础解 通过 1 + 3 组、Java · 对照解 通过 1 + 3 组、Java · 第三解 通过 1 + 3 组、Java · 第四解 通过 1 + 3 组。

另用[手推例子](../examples.json)和边界输入逐版复核，这些检查单独统计。

本题另有 30,000 次操作用于[专项测试](../check_design.py)。在 Hot 100 目录运行 `python3 -B check_design.py --only 208` 可复测本题所有版本。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
