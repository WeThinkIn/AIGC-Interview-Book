# 127. 单词接龙

困难 · 算法 · [原题](https://leetcode.cn/problems/word-ladder/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../126/README.md) · [下一题](../128/README.md)

每次改一个字母并使结果属于给定词表，求到达目标词所需最短序列的词数。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/word-ladder/submissions/764037601/) | 57/57 | 60 ms | 84.70% | 22.3 MB | 18.15% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 按单字符空位建立邻接桶，逐层寻找目标词

对词表中每个词轮流遮住一个字符，按所得模式分桶。从起点做广度优先搜索，读取一个桶后立刻删除。

### 为什么成立

相差一个字符的词必共享对应模式。首次访问这个桶时，全部未访问的邻居已经获得最小可能距离，之后再访问同桶无法缩短它。

时间复杂度为 `期望 O(NL²)`，辅助空间为 `O(NL²)`。

### 边界条件

起点本身也计为一个词。N 是词表大小，L 为词长，模式字符串的复制与哈希都要计入成本。

### Python 3

```python
from collections import defaultdict


class Solution:
    def ladderLength(self, beginWord, endWord, wordList):
        words = set(wordList)
        if endWord not in words:
            return 0
        buckets = defaultdict(list)
        for w in words:
            for i in range(len(w)):
                buckets[w[:i] + "*" + w[i + 1 :]].append(w)
        q = [beginWord]
        seen = {beginWord}
        distance = 1
        while q:
            more = []
            for w in q:
                if w == endWord:
                    return distance
                for i in range(len(w)):
                    for z in buckets.pop(w[:i] + "*" + w[i + 1 :], ()):
                        if z not in seen:
                            seen.add(z)
                            more.append(z)
            q = more
            distance += 1
        return 0
```

## C++ 与 Java 的实现细节

起点和终点同时向外按层搜索，每轮只扩展较小的前沿。首次命中对侧前沿时，双方已经跨过的总层数决定最短链长。期望时间 O(26NL²)，词集合存储 O(NL)。

### C++

```cpp
class Solution {
public:
    int ladderLength(string beginWord, string endWord, vector<string>& wordList) {
        unordered_set<string> words(wordList.begin(), wordList.end());
        if (!words.count(endWord)) return 0;
        unordered_set<string> left{beginWord}, right{endWord};
        words.erase(beginWord);
        words.erase(endWord);
        int steps = 1;
        while (!left.empty() && !right.empty()) {
            if (left.size() > right.size()) left.swap(right);
            unordered_set<string> next;
            steps++;
            for (auto w : left) {
                for (char& ch : w) {
                    char old = ch;
                    for (char c = 'a'; c <= 'z'; c++) {
                        ch = c;
                        if (right.count(w)) return steps;
                        if (words.erase(w)) next.insert(w);
                    }
                    ch = old;
                }
            }
            left.swap(next);
        }
        return 0;
    }
};
```

### Java

```java
class Solution {
    public int ladderLength(String beginWord, String endWord, List<String> wordList) {
        Set<String> words = new HashSet<>(wordList);
        if (!words.contains(endWord))
            return 0;
        Set<String> left = new HashSet<>(), right = new HashSet<>();
        left.add(beginWord);
        right.add(endWord);
        words.remove(beginWord);
        words.remove(endWord);
        int step = 1;
        while (!left.isEmpty() && !right.isEmpty()) {
            if (left.size() > right.size()) {
                Set<String> tmp = left;
                left = right;
                right = tmp;
            }
            step++;
            Set<String> next = new HashSet<>();
            for (String word : left) {
                char[] a = word.toCharArray();
                for (int i = 0; i < a.length; i++) {
                    char old = a[i];
                    for (char c = 'a'; c <= 'z'; c++) {
                        a[i] = c;
                        String s = new String(a);
                        if (right.contains(s))
                            return step;
                        if (words.remove(s))
                            next.add(s);
                    }
                    a[i] = old;
                }
            }
            left = next;
        }
        return 0;
    }
}
```

## 本地复核

Python 3 通过 2 + 85 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
