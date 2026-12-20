# 409. 最长回文串

简单 · 算法 · [原题](https://leetcode.cn/problems/longest-palindrome/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../408/README.md) · [下一题](../410/README.md)

给定字符集合，求通过任意重排可以构成的最长回文串长度。

Python 3 推荐先看[对照解](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/longest-palindrome/submissions/764048289/) | 98/98 | 1 ms | 62.45% | 19.3 MB | 15.68% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/longest-palindrome/submissions/764159774/) | 98/98 | 1 ms | 62.62% | 18.9 MB | 99.14% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 给至多一种奇数频次保留中心位

统计出现次数为奇数的字符种类。若不止一种，就从每种多余的奇数频次里各舍去一个字符。

### 为什么成立

回文串的非中心位置成对出现，因而至多有一种字符保留奇数个。扣除这些多余字符后，剩余字符按对称位置放置必然可行。

时间复杂度为 `O(n)`，辅助空间为 `O(Σ)，Σ 为可用字符种类数`。

### 边界条件

区分大小写。所有频次都是偶数时全部都能使用。

### Python 3 · 基础解

```python
from collections import Counter


class Solution:
    def longestPalindrome(self, s):
        odd = sum(v & 1 for v in Counter(s).values())
        return len(s) - max(0, odd - 1)
```

## 对有限字符集直接计算奇数频次

收集出现过的字母，分别调用字符串计数函数，统计出现次数为奇数的字母有几种。

每种字母都可拿出偶数部分放在回文两端。每个奇数频次还剩一个字符，其中最多选一个放在中心。

时间为 O(nu)，u 为不同字母数，至多五十二，辅助空间为 O(u)。大小写视为不同字母。如果没有奇数频次，不应额外添一个中心。

### Python 3 · 对照解

```python
class Solution:
    def longestPalindrome(self, s):
        odd = sum(s.count(c) % 2 for c in set(s))
        return len(s) - odd + bool(odd)
```

## C++ 与 Java 的实现细节

每个字符贡献不超过频次的最大偶数，如果仍有剩余，再放一个到中心。按英文字母大小写分别计数，时间 O(n)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    int longestPalindrome(string s) {
        int count[128] = {}, pairs = 0;
        for (char c : s)
            if (++count[c] % 2 == 0) pairs += 2;
        return pairs + (pairs < s.size());
    }
};
```

### Java

```java
class Solution {
    public int longestPalindrome(String s) {
        int[] count = new int[128];
        int pairs = 0;
        for (int i = 0; i < s.length(); i++)
            if (++count[s.charAt(i)] % 2 == 0) pairs += 2;
        return pairs + (pairs < s.length() ? 1 : 0);
    }
}
```

## 本地复核

基础解 通过 2 + 65 组、对照解 通过 2 + 65 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
