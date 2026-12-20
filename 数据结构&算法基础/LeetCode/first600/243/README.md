# 243. 最短单词距离

简单 · 算法 · [原题](https://leetcode.cn/problems/shortest-word-distance/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../242/README.md) · [下一题](../244/README.md)

在单词序列中找出两个不同目标词的最短下标距离。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0200-0299/0243.Shortest%20Word%20Distance/README.md)（CC BY-SA 4.0）核对题意和接口。方法签名依据公开资料整理，仍需与会员编辑器的当前模板核对。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](solution.py) | 会员题 · 仅本地 | — | — | — | — | — |
| [C++](solution.cpp) | 会员题 · 仅本地 | — | — | — | — | — |
| [Java](Solution.java) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 保存另一个目标词最近的位置

逐项记录目标词上次出现的位置。命中其中一个时，若另一个已经出现，就用两者的距离尝试更新答案。

### 为什么成立

固定一对出现位置中较晚的那个后，另一词在它之前越靠后距离越小。只保留最近一次即可覆盖全局最短的一对。

时间复杂度为 `O(n) 次单词比较`，辅助空间为 `O(1)`。

### 边界条件

题目保证两个目标词均存在且不同。尚未遇到另一词时不能使用初始下标。

### Python 3

```python
class Solution:
    def shortestDistance(self, wordsDict, word1, word2):
        a = b = -1
        ans = len(wordsDict)
        for i, w in enumerate(wordsDict):
            if w == word1:
                a = i
                if b >= 0:
                    ans = min(ans, i - b)
            elif w == word2:
                b = i
                if a >= 0:
                    ans = min(ans, i - a)
        return ans
```

## C++ 与 Java 的实现细节

只记录上一次命中目标词的位置。当前命中与上次命中属于不同目标时就计算距离。单词长度有界时，时间 O(n)，辅助空间 O(1)。

### C++

```cpp
class Solution {
public:
    int shortestDistance(vector<string>& wordsDict, string word1, string word2) {
        int last = -1, best = wordsDict.size();
        for (int i = 0; i < wordsDict.size(); i++) {
            if (wordsDict[i] != word1 && wordsDict[i] != word2) continue;
            if (last >= 0 && (wordsDict[i] != wordsDict[last])) best = min(best, i - last);
            last = i;
        }
        return best;
    }
};
```

### Java

```java
class Solution {
    public int shortestDistance(String[] wordsDict, String word1, String word2) {
        int last = -1, best = wordsDict.length;
        for (int i = 0; i < wordsDict.length; i++) {
            if (!wordsDict[i].equals(word1) && !wordsDict[i].equals(word2)) continue;
            if (last >= 0 && (!wordsDict[i].equals(wordsDict[last])))
                best = Math.min(best, i - last);
            last = i;
        }
        return best;
    }
}
```

## 本地复核

Python 3 通过 240 项断言、C++ 通过 0 + 15 组、Java 通过 0 + 15 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
