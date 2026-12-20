# 387. 字符串中的第一个唯一字符

简单 · 算法 · [原题](https://leetcode.cn/problems/first-unique-character-in-a-string/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../386/README.md) · [下一题](../388/README.md)

返回第一个只出现一次的字符的下标，若不存在则返回 −1。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/first-unique-character-in-a-string/submissions/764047032/) | 107/107 | 50 ms | 80.41% | 19.5 MB | 45.75% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 先统计次数再按原顺序找首项

第一遍记录每个字符在完整字符串中的出现次数，第二遍从左向右检索频数为一的字符。

### 为什么成立

完整频数能准确判断唯一性，按原下标递增首次命中就保证了位置最靠前。

时间复杂度为 `O(n)`，辅助空间为 `O(Σ)，Σ 为不同字母数`。

### 边界条件

第一次出现的字符仍可能在后文重复，必须先得到全串的频数。

### Python 3

```python
from collections import Counter


class Solution:
    def firstUniqChar(self, s):
        freq = Counter(s)
        for i, c in enumerate(s):
            if freq[c] == 1:
                return i
        return -1
```

## C++ 与 Java 的实现细节

第一遍统计 26 个字母的频次，第二遍按原顺序找第一个频次为一的位置。时间 O(n)，额外空间 O(1)。

### C++

```cpp
class Solution {
public:
    int firstUniqChar(string s) {
        int freq[26] = {};
        for (char c : s)
            freq[c - 'a']++;
        for (int i = 0; i < s.size(); i++)
            if (freq[s[i] - 'a'] == 1) return i;
        return -1;
    }
};
```

### Java

```java
class Solution {
    public int firstUniqChar(String s) {
        int[] freq = new int[26];
        for (int i = 0; i < s.length(); i++)
            freq[s.charAt(i) - 'a']++;
        for (int i = 0; i < s.length(); i++)
            if (freq[s.charAt(i) - 'a'] == 1) return i;
        return -1;
    }
}
```

## 本地复核

Python 3 通过 3 + 75 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
