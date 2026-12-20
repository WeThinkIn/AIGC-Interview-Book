# 159. 至多包含两个不同字符的最长子串

中等 · 算法 · [原题](https://leetcode.cn/problems/longest-substring-with-at-most-two-distinct-characters/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../158/README.md) · [下一题](../160/README.md)

求至多含两种不同字符的最长连续子串长度。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0100-0199/0159.Longest%20Substring%20with%20At%20Most%20Two%20Distinct%20Characters/README.md)（CC BY-SA 4.0）核对题意和接口。方法签名依据公开资料整理，仍需与会员编辑器的当前模板核对。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](solution.py) | 会员题 · 仅本地 | — | — | — | — | — |
| [C++](solution.cpp) | 会员题 · 仅本地 | — | — | — | — | — |
| [Java](Solution.java) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 记住末尾连续段和上一个不同字符

保留窗口末尾相同字符的起点，以及最近两种字符。遇到第三种字符时，窗口只能从刚才的末尾连续段重新开始。

### 为什么成立

第三种字符到来后，若再向左跨出末尾那一段，必然又包含另一种旧字符。保留该段正好得到以当前位置结尾的最长合法窗口。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

全相同字符或空串都不需要特殊分支。

### Python 3

```python
class Solution:
    def lengthOfLongestSubstringTwoDistinct(self, s):
        left = tail = best = 0
        last = other = None
        for i, c in enumerate(s):
            if c != last:
                if c != other:
                    left = tail
                tail = i
                other, last = last, c
            best = max(best, i - left + 1)
        return best
```

## C++ 与 Java 的实现细节

右端加入字母时更新种类数，超过 2 种后不断移走左端，直到窗口重新合法。两个指针都只向前走，固定字符集下时间 O(n)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    int lengthOfLongestSubstringTwoDistinct(string s) {
        int counts[256] = {}, distinct = 0, ans = 0, l = 0;
        for (int i = 0; i < s.size(); i++) {
            if (counts[(unsigned char)s[i]]++ == 0) distinct++;
            while (distinct > 2) {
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
    public int lengthOfLongestSubstringTwoDistinct(String s) {
        int[] counts = new int[256];
        int distinct = 0, ans = 0, l = 0;
        for (int i = 0; i < s.length(); i++) {
            if (counts[s.charAt(i)]++ == 0) distinct++;
            while (distinct > 2) {
                if (--counts[s.charAt(l++)] == 0) distinct--;
            }
            ans = Math.max(ans, i - l + 1);
        }
        return ans;
    }
}
```

## 本地复核

Python 3 通过 3280 项断言、C++ 通过 0 + 15 组、Java 通过 0 + 15 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
