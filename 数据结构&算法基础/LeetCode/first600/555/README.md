# 555. 分割连接字符串

中等 · 算法 · [原题](https://leetcode.cn/problems/split-concatenated-strings/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../554/README.md) · [下一题](../556/README.md)

各段可以独立翻转，再把首尾相连的字符串切开一次，求字典序最大结果。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0500-0599/0555.Split%20Concatenated%20Strings/README.md)（CC BY-SA 4.0）核对题意和接口。方法签名依据公开资料整理，仍需与会员编辑器的当前模板核对。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](solution.py) | 会员题 · 仅本地 | — | — | — | — | — |
| [C++](solution.cpp) | 会员题 · 仅本地 | — | — | — | — | — |
| [Java](Solution.java) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 固定切点后独立选择其余单词方向

预先让每个完整单词取正反方向中的较大者。只枚举含最大字符的切点单词，逐个尝试两种方向及所有以最大字符开头的切法。

### 为什么成立

固定切割单词、方向和位置后，其余单词都以完整等长片段出现，逐段选择较大方向不会使结果变差。最优串首字符一定是全局最大字符。

时间复杂度为 `O(S²)，S 为总字符数`，辅助空间为 `O(S)`。

### 边界条件

切割单词可能翻转后整体较小，却能在内部产生更大的开头，因此它必须尝试两个方向。

### Python 3

```python
class Solution:
    def splitLoopedString(self, strs):
        chosen = [max(w, w[::-1]) for w in strs]
        joined = "".join(chosen)
        peak = max(joined)
        offset = 0
        best = ""
        for w in chosen:
            if peak in w:
                middle = joined[offset + len(w) :] + joined[:offset]
                for part in (w, w[::-1]):
                    for k, c in enumerate(part):
                        if c == peak:
                            best = max(best, part[k:] + middle + part[:k])
            offset += len(w)
        return best
```

## C++ 与 Java 的实现细节

切口所在单词之外的各段都选正反两种形式中字典序较大的一个。枚举切口单词、它的两个方向和起点，只需要尝试全局最大字符所在位置。总长度为 S，时间 O(S²)，空间 O(S)。

### C++

```cpp
class Solution {
public:
    string splitLoopedString(vector<string>& strs) {
        string all;
        for (auto& s : strs)
            all += max(s, string(s.rbegin(), s.rend()));
        char high = *max_element(all.begin(), all.end());
        int offset = 0;
        string best;
        for (auto s : strs) {
            string mid = all.substr(offset + s.size()) + all.substr(0, offset);
            for (int pass = 0; pass < 2; pass++) {
                for (int i = 0; i < s.size(); i++)
                    if (s[i] == high) best = max(best, s.substr(i) + mid + s.substr(0, i));
                reverse(s.begin(), s.end());
            }
            offset += s.size();
        }
        return best;
    }
};
```

### Java

```java
class Solution {
    public String splitLoopedString(String[] strs) {
        StringBuilder seq = new StringBuilder();
        char high = 0;
        for (String s : strs) {
            String t = new StringBuilder(s).reverse().toString();
            seq.append(s.compareTo(t) > 0 ? s : t);
            for (int j = 0; j < s.length(); j++)
                if (s.charAt(j) > high) high = s.charAt(j);
        }
        String best = "";
        int offset = 0;
        for (String s : strs) {
            String mid = seq.substring(offset + s.length()) + seq.substring(0, offset);
            String rev = new StringBuilder(s).reverse().toString();
            for (String t : new String[] {s, rev})
                for (int i = 0; i < t.length(); i++)
                    if (t.charAt(i) == high) {
                        String x = t.substring(i) + mid + t.substring(0, i);
                        if (x.compareTo(best) > 0) best = x;
                    }
            offset += s.length();
        }
        return best;
    }
}
```

## 本地复核

Python 3 通过 100 项断言、C++ 通过 0 + 15 组、Java 通过 0 + 15 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
