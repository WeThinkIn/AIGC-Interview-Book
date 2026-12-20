# 126. 单词接龙 II

困难 · 算法 · [原题](https://leetcode.cn/problems/word-ladder-ii/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../125/README.md) · [下一题](../127/README.md)

每次改动一个字母并经过词典中的词，返回起点到终点的所有最短转换路径。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/word-ladder-ii/submissions/764037541/) | 38/38 | 18 ms | 78.95% | 19.6 MB | 52.63% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 按层记录全部最短前驱

对 n 个长度为 L 的单词做广度优先搜索。整层处理完才从候选集合删去新词，并为新词记录这一层中所有可达的父节点。最后从终点往前枚举路径。

### 为什么成立

每个新词的父节点都在上一层，沿前驱边回溯每次都减少一步。首次到达终点的整层恰好收集了所有最短路径的末条边，递归套用便不重不漏。

时间复杂度为 `O(26nL² + P)，P 为输出中的单词总数`，辅助空间为 `O(nL + E)，E 为前驱边数`。

### 边界条件

发现终点时仍要完成本层。起点若出现在词典中需先移除，避免回到起点。

### Python 3

```python
from collections import defaultdict
from string import ascii_lowercase


class Solution:
    def findLadders(self, beginWord, endWord, wordList):
        remaining = set(wordList)
        if endWord not in remaining:
            return []
        remaining.discard(beginWord)
        parents = defaultdict(list)
        frontier = {beginWord}
        while frontier and endWord not in frontier:
            nxt = set()
            for word in frontier:
                for i in range(len(word)):
                    left, right = word[:i], word[i + 1 :]
                    for ch in ascii_lowercase:
                        other = left + ch + right
                        if other in remaining:
                            parents[other].append(word)
                            nxt.add(other)
            remaining.difference_update(nxt)
            frontier = nxt
        if not frontier:
            return []
        out, path = [], [endWord]

        def emit(word):
            if word == beginWord:
                out.append(path[::-1])
                return
            for prev in parents[word]:
                path.append(prev)
                emit(prev)
                path.pop()

        emit(endWord)
        return out
```

## C++ 与 Java 的实现细节

广度优先搜索按整层移除已发现单词，让同一深度的所有前驱都能被记录。到达终点后逆向枚举前驱链。词数 N、词长 L 时，查询期望 O(26NL²)，另计路径输出，空间主要用于前驱图。

### C++

```cpp
class Solution {
public:
    vector<vector<string>> findLadders(string beginWord, string endWord,
                                       vector<string>& wordList) {
        unordered_set<string> unused(wordList.begin(), wordList.end());
        if (!unused.count(endWord)) return {};
        unordered_map<string, vector<string>> prev;
        unordered_set<string> level{beginWord};
        unused.erase(beginWord);
        while (!level.empty() && !level.count(endWord)) {
            unordered_set<string> next;
            for (auto& s : level) {
                string t = s;
                for (int i = 0; i < t.size(); i++) {
                    for (char c = 'a'; c <= 'z'; c++) {
                        t[i] = c;
                        if (unused.count(t)) {
                            prev[t].push_back(s);
                            next.insert(t);
                        }
                    }
                    t[i] = s[i];
                }
            }
            for (auto& w : next) unused.erase(w);
            level.swap(next);
        }
        vector<vector<string>> out;
        vector<string> path{endWord};
        auto collect = [&](auto&& self, const string& s) -> void {
            if (s == beginWord) {
                out.emplace_back(path.rbegin(), path.rend());
                return;
            }
            auto it = prev.find(s);
            if (it == prev.end()) return;
            for (auto& w : it->second) {
                path.push_back(w);
                self(self, w);
                path.pop_back();
            }
        };
        collect(collect, endWord);
        return out;
    }
};
```

### Java

```java
class Solution {
    private void gather(String s, String start, Map<String, List<String>> prev,
        Deque<String> path, List<List<String>> out) {
        path.addFirst(s);
        if (s.equals(start))
            out.add(new ArrayList<>(path));
        else if (prev.containsKey(s))
            for (String x : prev.get(s)) gather(x, start, prev, path, out);
        path.removeFirst();
    }
    public List<List<String>> findLadders(
        String beginWord, String endWord, List<String> wordList) {
        Set<String> unused = new HashSet<>(wordList), level = new HashSet<>();
        Map<String, List<String>> prev = new HashMap<>();
        List<List<String>> out = new ArrayList<>();
        if (!unused.contains(endWord))
            return out;
        level.add(beginWord);
        unused.remove(beginWord);
        while (!level.isEmpty() && !level.contains(endWord)) {
            Set<String> next = new HashSet<>();
            for (String s : level) {
                char[] t = s.toCharArray();
                for (int i = 0; i < t.length; i++) {
                    for (char c = 'a'; c <= 'z'; c++) {
                        t[i] = c;
                        String v = new String(t);
                        if (unused.contains(v)) {
                            prev.computeIfAbsent(v, k -> new ArrayList<>()).add(s);
                            next.add(v);
                        }
                    }
                    t[i] = s.charAt(i);
                }
            }
            unused.removeAll(next);
            level = next;
        }
        gather(endWord, beginWord, prev, new ArrayDeque<>(), out);
        return out;
    }
}
```

## 本地复核

Python 3 通过 2 + 100 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
