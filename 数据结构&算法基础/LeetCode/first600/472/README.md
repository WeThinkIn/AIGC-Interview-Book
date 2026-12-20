# 472. 连接词

困难 · 算法 · [原题](https://leetcode.cn/problems/concatenated-words/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../471/README.md) · [下一题](../473/README.md)

找出能由至少两个更短词拼接而成的输入单词。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/concatenated-words/submissions/764051219/) | 43/43 | 118 ms | 97.14% | 21.1 MB | 88.57% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 沿可分割前缀尝试已有单词长度

将全部单词放入集合并记录出现过的长度。每次从已能拆分的前缀末尾出发，尝试所有可行的短词长度，若命中词典就标记新的结束位置。

### 为什么成立

每条前缀转移恰好追加一个真实短词。任一合法拆分的所有边界都会按从小到大的顺序被标记，因此最后位置可达与存在拆分等价。

时间复杂度为 `最坏 O(ΣL³)，L 为各单词长度`，辅助空间为 `O(N+Lmax)，N 为单词数`。

### 边界条件

禁止长度等于原词的转移，以免把词本身算作组合。切片与字符串哈希要计入最坏时间。

### Python 3

```python
class Solution:
    def findAllConcatenatedWordsInADict(self, words):
        words_set = set(words)
        lengths = sorted(set(map(len, words)))
        answer = []
        for word in words:
            n = len(word)
            good = [False] * (n + 1)
            good[0] = True
            for i in range(n):
                if not good[i]:
                    continue
                for size in lengths:
                    j = i + size
                    if j > n or size == n:
                        break
                    if word[i:j] in words_set:
                        good[j] = True
                if good[n]:
                    answer.append(word)
                    break
        return answer
```

## C++ 与 Java 的实现细节

先将所有单词写入字典树。每个词从可达切点继续匹配，第一段必须短于整词。到达终点便证明至少连接了两个词。总字符数 S、最长词长 L，最坏时间 O(SL)，额外空间 O(S)。

### C++

```cpp
class Solution {
public:
    vector<string> findAllConcatenatedWordsInADict(vector<string>& words) {
        vector<array<int, 26>> next(1);
        vector<char> end(1);
        for (auto& w : words) {
            int p = 0;
            for (char c : w) {
                int k = c - 'a';
                if (!next[p][k]) {
                    next[p][k] = next.size();
                    next.emplace_back();
                    end.push_back(0);
                }
                p = next[p][k];
            }
            end[p] = 1;
        }
        vector<string> out;
        for (auto& w : words) {
            int n = w.size();
            vector<char> ok(n + 1);
            ok[0] = 1;
            for (int i = 0; i < n && !ok[n]; i++)
                if (ok[i]) {
                    int p = 0;
                    for (int j = i; j < n; j++) {
                        p = next[p][w[j] - 'a'];
                        if (!p) break;
                        if (end[p] && (i || j + 1 < n)) ok[j + 1] = 1;
                    }
                }
            if (n && ok[n]) out.push_back(w);
        }
        return out;
    }
};
```

### Java

```java
class Solution {
    private static class Node {
        Node[] next = new Node[26];
        boolean end;
    }
    public List<String> findAllConcatenatedWordsInADict(String[] words) {
        Node root = new Node();
        for (String word : words) {
            Node p = root;
            for (int i = 0; i < word.length(); i++) {
                int c = word.charAt(i) - 'a';
                if (p.next[c] == null) p.next[c] = new Node();
                p = p.next[c];
            }
            p.end = true;
        }
        List<String> out = new ArrayList<>();
        for (String w : words) {
            int n = w.length();
            boolean[] ok = new boolean[n + 1];
            ok[0] = true;
            for (int i = 0; i < n && !ok[n]; i++)
                if (ok[i]) {
                    Node p = root;
                    for (int j = i; j < n; j++) {
                        p = p.next[w.charAt(j) - 'a'];
                        if (p == null) break;
                        if (p.end && (i > 0 || j + 1 < n)) ok[j + 1] = true;
                    }
                }
            if (n > 0 && ok[n]) out.add(w);
        }
        return out;
    }
}
```

## 本地复核

Python 3 通过 2 + 65 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
