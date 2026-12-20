# 527. 单词缩写

困难 · 算法 · [原题](https://leetcode.cn/problems/word-abbreviation/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../526/README.md) · [下一题](../528/README.md)

逐步保留更长前缀来消除单词缩写冲突，只在确实缩短时使用缩写。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0500-0599/0527.Word%20Abbreviation/README.md)（CC BY-SA 4.0）核对题意和接口。方法签名依据公开资料整理，仍需与会员编辑器的当前模板核对。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](solution.py) | 会员题 · 仅本地 | — | — | — | — | — |
| [C++](solution.cpp) | 会员题 · 仅本地 | — | — | — | — | — |
| [Java](Solution.java) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 分组排序与相邻最长公共前缀

按词长与末字母分组，组内排序。比较相邻词的公共前缀，给每个词保留比左右两侧最大公共前缀多一位的前缀。

### 为什么成立

同长度的前缀若产生相同缩写，原词长度和末字母必然相同。共享某个前缀的词在有序表中连续，因此左右邻居就能确定消除所有冲突的最短长度。

时间复杂度为 `O(S log(n+1))，S 为所有字符总数`，辅助空间为 `O(n)，不计输出`。

### 边界条件

各词互不相同。剩余可省略字符少于两个时保留原词，按原下标还原结果顺序。

### Python 3

```python
from collections import defaultdict


class Solution:
    def wordsAbbreviation(self, words):
        groups = defaultdict(list)
        for i, w in enumerate(words):
            groups[len(w), w[-1]].append((w, i))
        ans = words.copy()
        for group in groups.values():
            group.sort()
            keep = [1] * len(group)
            for k in range(1, len(group)):
                a, b = group[k - 1][0], group[k][0]
                j = 0
                while a[j] == b[j]:
                    j += 1
                keep[k - 1] = max(keep[k - 1], j + 1)
                keep[k] = j + 1
            for (w, i), k in zip(group, keep):
                omit = len(w) - 1 - k
                if omit > 1:
                    ans[i] = w[:k] + str(omit) + w[-1]
        return ans
```

## C++ 与 Java 的实现细节

只有长度和末字母都相同的词可能产生相同缩写。分组后按字典序排序，词与组内其他词的最长公共前缀必然出现在相邻词之间。保留再多一位即可区分，不能缩短的词直接保留。n 个词、最长长度 L，时间 O(nL log(n+1))，辅助索引空间 O(n)。

### C++

```cpp
class Solution {
public:
    vector<string> wordsAbbreviation(vector<string>& words) {
        int n = words.size();
        vector<int> ids(n), keep(n, 1);
        iota(ids.begin(), ids.end(), 0);
        sort(ids.begin(), ids.end(), [&](int i, int j) {
            auto& a = words[i];
            auto& b = words[j];
            if (a.size() != b.size()) return a.size() < b.size();
            if (a.back() != b.back()) return a.back() < b.back();
            return a < b;
        });
        for (int k = 1; k < n; k++) {
            int i = ids[k - 1], j = ids[k];
            auto& a = words[i];
            auto& b = words[j];
            if (a.size() != b.size() || a.back() != b.back()) continue;
            int p = 0;
            while (p < a.size() && a[p] == b[p])
                p++;
            keep[i] = max(keep[i], p + 1);
            keep[j] = p + 1;
        }
        vector<string> out;
        for (int i = 0; i < n; i++) {
            auto& w = words[i];
            int d = (int)w.size() - keep[i] - 1;
            out.push_back(d > 1 ? w.substr(0, keep[i]) + to_string(d) + w.back() : w);
        }
        return out;
    }
};
```

### Java

```java
class Solution {
    public List<String> wordsAbbreviation(List<String> words) {
        int n = words.size();
        Integer[] ids = new Integer[n];
        int[] keep = new int[n];
        Arrays.fill(keep, 1);
        for (int i = 0; i < n; i++)
            ids[i] = i;
        Arrays.sort(ids, (i, j) -> {
            String a = words.get(i), b = words.get(j);
            int m = a.length();
            if (m != b.length()) return m - b.length();
            if (a.charAt(m - 1) != b.charAt(m - 1)) return a.charAt(m - 1) - b.charAt(m - 1);
            return a.compareTo(b);
        });
        for (int k = 1; k < n; k++) {
            int i = ids[k - 1], j = ids[k];
            String a = words.get(i), b = words.get(j);
            int m = a.length();
            if (m != b.length() || a.charAt(m - 1) != b.charAt(m - 1)) continue;
            int p = 0;
            while (p < m && a.charAt(p) == b.charAt(p))
                p++;
            keep[i] = Math.max(keep[i], p + 1);
            keep[j] = p + 1;
        }
        List<String> ans = new ArrayList<>();
        for (int i = 0; i < n; i++) {
            String w = words.get(i);
            int d = w.length() - keep[i] - 1;
            ans.add(d > 1 ? w.substring(0, keep[i]) + d + w.charAt(w.length() - 1) : w);
        }
        return ans;
    }
}
```

## 本地复核

Python 3 通过 101 项断言、C++ 通过 0 + 15 组、Java 通过 0 + 15 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
