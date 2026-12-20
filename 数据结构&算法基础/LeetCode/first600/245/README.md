# 245. 最短单词距离 III

中等 · 算法 · [原题](https://leetcode.cn/problems/shortest-word-distance-iii/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../244/README.md) · [下一题](../246/README.md)

两个目标词可以相同，求代表它们的两个不同下标间的最短距离。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0200-0299/0245.Shortest%20Word%20Distance%20III/README.md)（CC BY-SA 4.0）核对题意和接口。方法签名依据公开资料整理，仍需与会员编辑器的当前模板核对。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](solution.py) | 会员题 · 仅本地 | — | — | — | — | — |
| [C++](solution.cpp) | 会员题 · 仅本地 | — | — | — | — | — |
| [Java](Solution.java) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 在过滤后的目标词序列中比较相邻项

只在读到目标词时更新最近的有效下标。目标相同时比较相邻两次出现，目标不同时只在前后命中不同词时比较。

### 为什么成立

最短对之间若还存在目标词，总可以把一个端点移向它而缩短距离。因此只需检查过滤后相邻且类型合法的命中。

时间复杂度为 `O(n) 次单词比较`，辅助空间为 `O(1)`。

### 边界条件

即使两个目标相同，也要先比较再保存当前下标，不能重复使用同一个位置。

### Python 3

```python
class Solution:
    def shortestWordDistance(self, wordsDict, word1, word2):
        last = -1
        best = len(wordsDict)
        for i, w in enumerate(wordsDict):
            if w != word1 and w != word2:
                continue
            if last >= 0 and (word1 == word2 or wordsDict[last] != w):
                best = min(best, i - last)
            last = i
        return best
```

## C++ 与 Java 的实现细节

只记录上一次命中目标词的位置。当前命中与上次命中属于不同目标时就计算距离。两个目标相同时，直接比较同一词的相邻出现位置。单词长度有界时，时间 O(n)，辅助空间 O(1)。

### C++

```cpp
class Solution {
public:
    int shortestWordDistance(vector<string>& wordsDict, string word1, string word2) {
        int last = -1, best = wordsDict.size();
        for (int i = 0; i < wordsDict.size(); i++) {
            if (wordsDict[i] != word1 && wordsDict[i] != word2) continue;
            if (last >= 0 && (word1 == word2 || wordsDict[i] != wordsDict[last]))
                best = min(best, i - last);
            last = i;
        }
        return best;
    }
};
```

### Java

```java
class Solution {
    public int shortestWordDistance(String[] wordsDict, String word1, String word2) {
        int last = -1, best = wordsDict.length;
        for (int i = 0; i < wordsDict.length; i++) {
            if (!wordsDict[i].equals(word1) && !wordsDict[i].equals(word2)) continue;
            if (last >= 0 && (word1.equals(word2) || !wordsDict[i].equals(wordsDict[last])))
                best = Math.min(best, i - last);
            last = i;
        }
        return best;
    }
}
```

## 本地复核

Python 3 通过 360 项断言、C++ 通过 0 + 15 组、Java 通过 0 + 15 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
