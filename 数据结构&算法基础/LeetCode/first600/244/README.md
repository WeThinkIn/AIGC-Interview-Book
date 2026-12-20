# 244. 最短单词距离 II

中等 · 算法 · [原题](https://leetcode.cn/problems/shortest-word-distance-ii/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../243/README.md) · [下一题](../245/README.md)

固定一个单词列表，多次回答两个不同单词的最短位置距离。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0200-0299/0244.Shortest%20Word%20Distance%20II/README.md)（CC BY-SA 4.0）核对题意和接口。方法签名依据公开资料整理，仍需与会员编辑器的当前模板核对。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](solution.py) | 会员题 · 仅本地 | — | — | — | — | — |
| [C++](solution.cpp) | 会员题 · 仅本地 | — | — | — | — | — |
| [Java](Solution.java) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 建立单词到有序下标的倒排表

首次遍历按单词收集递增下标。查询时从两个下标列表的首项开始比较，移动当前下标较小的一侧。

### 为什么成立

较小的一项与另一侧之后更大的位置相配只会更远，因此可以直接排除。每次推进一侧直到有一张表耗尽。

时间复杂度为 `预处理 O(n)，单次查询 O(a+b)，a、b 为两词出现次数`，辅助空间为 `O(n)`。

### 边界条件

两词不同，距离达到一时已无法更小，可以停止。

### Python 3

```python
from collections import defaultdict


class WordDistance:
    def __init__(self, wordsDict):
        self.pos = defaultdict(list)
        for i, w in enumerate(wordsDict):
            self.pos[w].append(i)

    def shortest(self, word1, word2):
        a, b = self.pos[word1], self.pos[word2]
        i = j = 0
        best = abs(a[0] - b[0])
        while i < len(a) and j < len(b):
            diff = a[i] - b[j]
            best = min(best, abs(diff))
            if best == 1:
                break
            if diff < 0:
                i += 1
            else:
                j += 1
        return best
```

## C++ 与 Java 的实现细节

一次预处理为每个词保存升序下标表。每次查询用两个指针比较距离，当前位置较小的一方继续前移。构造时间与空间 O(n)，两词出现 a、b 次时查询 O(a+b)。

### C++

```cpp
class WordDistance {
    unordered_map<string, vector<int>> pos;

public:
    WordDistance(vector<string>& wordsDict) {
        for (int i = 0; i < wordsDict.size(); i++)
            pos[wordsDict[i]].push_back(i);
    }
    int shortest(string word1, string word2) {
        const auto& a = pos.at(word1);
        const auto& b = pos.at(word2);
        int i = 0, j = 0, best = INT_MAX;
        while (i < a.size() && j < b.size()) {
            best = min(best, abs(a[i] - b[j]));
            if (a[i] < b[j])
                i++;
            else
                j++;
        }
        return best;
    }
};
```

### Java

```java
class WordDistance {
    private final Map<String, List<Integer>> pos = new HashMap<>();
    public WordDistance(String[] wordsDict) {
        for (int i = 0; i < wordsDict.length; i++)
            pos.computeIfAbsent(wordsDict[i], k -> new ArrayList<>()).add(i);
    }
    public int shortest(String word1, String word2) {
        var a = pos.get(word1);
        var b = pos.get(word2);
        int i = 0, j = 0, best = Integer.MAX_VALUE;
        while (i < a.size() && j < b.size()) {
            int x = a.get(i), y = b.get(j);
            best = Math.min(best, Math.abs(x - y));
            if (x < y)
                i++;
            else
                j++;
        }
        return best;
    }
}
```

## 本地复核

Python 3 通过 240 项断言、C++ 通过 0 + 2 组、Java 通过 0 + 2 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
