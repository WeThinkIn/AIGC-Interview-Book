# 340. 至多包含 K 个不同字符的最长子串

中等 · 算法 · [原题](https://leetcode.cn/problems/longest-substring-with-at-most-k-distinct-characters/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../339/README.md) · [下一题](../341/README.md)

求至多含 k 种不同字符的最长子串长度。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0300-0399/0340.Longest%20Substring%20with%20At%20Most%20K%20Distinct%20Characters/README.md)（CC BY-SA 4.0）核对题意和接口。方法签名依据公开资料整理，仍需与会员编辑器的当前模板核对。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](solution.py) | 会员题 · 仅本地 | — | — | — | — | — |
| [C++](solution.cpp) | 会员题 · 仅本地 | — | — | — | — | — |
| [Java](Solution.java) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 窗口中只保留仍有出现的字符

右端加入字符并计数。若种类过多，反复移走最左字符，到频次为零时删除该键，恢复合法后更新长度。

### 为什么成立

收缩前超出种类限制的窗口及其更长前缀都不合格。第一次恢复合法时，得到以当前右端结束的最长允许子串。

时间复杂度为 `O(n) 期望时间`，辅助空间为 `O(min(n,k+1))`。

### 边界条件

k 为零时每加入一个字符都马上移出，答案保持零。

### Python 3

```python
class Solution:
    def lengthOfLongestSubstringKDistinct(self, s, k):
        count = {}
        left = best = 0
        for right, c in enumerate(s):
            count[c] = count.get(c, 0) + 1
            while len(count) > k:
                x = s[left]
                count[x] -= 1
                if not count[x]:
                    del count[x]
                left += 1
            best = max(best, right - left + 1)
        return best
```

## C++ 与 Java 的实现细节

右端加入字母时更新种类数，超过 k 种后不断移走左端，直到窗口重新合法。两个指针都只向前走，固定字符集下时间 O(n)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    int lengthOfLongestSubstringKDistinct(string s, int k) {
        int counts[256] = {}, distinct = 0, ans = 0, l = 0;
        for (int i = 0; i < s.size(); i++) {
            if (counts[(unsigned char)s[i]]++ == 0) distinct++;
            while (distinct > k) {
                if (--counts[(unsigned char)s[l++]] == 0) distinct--;
            }
            ans = max(ans, i - l + 1);
        }
        return ans;
    }
};
```

### Java

```java
class Solution {
    public int lengthOfLongestSubstringKDistinct(String s, int k) {
        int[] counts = new int[256];
        int distinct = 0, ans = 0, l = 0;
        for (int i = 0; i < s.length(); i++) {
            if (counts[s.charAt(i)]++ == 0) distinct++;
            while (distinct > k) {
                if (--counts[s.charAt(l++)] == 0) distinct--;
            }
            ans = Math.max(ans, i - l + 1);
        }
        return ans;
    }
}
```

## 本地复核

Python 3 通过 13120 项断言、C++ 通过 0 + 15 组、Java 通过 0 + 15 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
