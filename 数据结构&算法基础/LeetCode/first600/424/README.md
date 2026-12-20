# 424. 替换后的最长重复字符

中等 · 算法 · [原题](https://leetcode.cn/problems/longest-repeating-character-replacement/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../423/README.md) · [下一题](../425/README.md)

最多替换 k 个字符，求能变成同一种字母的最长连续子串长度。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/longest-repeating-character-replacement/submissions/764048958/) | 54/54 | 64 ms | 97.26% | 19.2 MB | 98.63% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 用历史最高频数控制窗口长度

右端逐个读入字符，保存窗口里曾出现的最高同字符数量。当新长度超过该数量加 k 时，左端也前进一步，让窗口长度保持不变。

### 为什么成立

窗口每轮只可能增长或维持。最高频数刚增大时有真实窗口达到该频数，之后可以把这段扩展至最高频数加 k 而仍能完成替换。过期的高频记录只会保留已有长度，不会凭空创造更长的可行值。

时间复杂度为 `O(n)`，辅助空间为 `O(Σ)，题设仅含大写字母`。

### 边界条件

这里求的是最大长度，扫描结束时保留下来的窗口本身未必是一个最优方案。

### Python 3

```python
class Solution:
    def characterReplacement(self, s, k):
        count = {}
        left = largest = 0
        for right, c in enumerate(s):
            count[c] = count.get(c, 0) + 1
            largest = max(largest, count[c])
            if right - left + 1 > largest + k:
                count[s[left]] -= 1
                left += 1
        return len(s) - left
```

## C++ 与 Java 的实现细节

窗口只在有机会打破长度纪录时增长。记录扫描至今见过的最高单字母频次，长度超过该频次加 k 就同步移走左端。旧频次能维持已达到的长度，无法凭空创造更长纪录。时间 O(n)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    int characterReplacement(string s, int k) {
        int f[26] = {}, best = 0, l = 0;
        for (int r = 0; r < s.size(); r++) {
            best = max(best, ++f[s[r] - 'A']);
            if (r - l + 1 > best + k) --f[s[l++] - 'A'];
        }
        return s.size() - l;
    }
};
```

### Java

```java
class Solution {
    public int characterReplacement(String s, int k) {
        int[] f = new int[26];
        int best = 0, l = 0;
        for (int r = 0; r < s.length(); r++) {
            best = Math.max(best, ++f[s.charAt(r) - 'A']);
            if (r - l + 1 > best + k) --f[s.charAt(l++) - 'A'];
        }
        return s.length() - l;
    }
}
```

## 本地复核

Python 3 通过 2 + 65 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
