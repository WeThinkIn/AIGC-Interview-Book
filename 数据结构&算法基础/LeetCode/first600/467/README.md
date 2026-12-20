# 467. 环绕字符串中唯一的子字符串

中等 · 算法 · [原题](https://leetcode.cn/problems/unique-substrings-in-wraparound-string/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../466/README.md) · [下一题](../468/README.md)

求输入中有多少种不同子串也出现在无限循环的小写字母表中。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/unique-substrings-in-wraparound-string/submissions/764051050/) | 82/82 | 17 ms | 100.00% | 19.4 MB | 17.09% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 按结尾字母统计最长环形连续段

扫描时记录当前连续后缀长度，若下一字母不是按字母表循环的后继就重置为一。按末尾字母保存历史最大长度。

### 为什么成立

合法串的末字母和长度唯一决定整串。以同一字母结尾的最长合法串，其每个非空后缀都可取到，故该字母贡献恰为最大长度。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

z 的下一个字母是 a。相同字母结尾的重复片段只保留最长值。

### Python 3

```python
class Solution:
    def findSubstringInWraproundString(self, s):
        best = [0] * 26
        prev = -2
        length = 0
        for c in s:
            x = ord(c) - 97
            length = length + 1 if x == prev + 1 or (prev == 25 and x == 0) else 1
            if length > best[x]:
                best[x] = length
            prev = x
        return sum(best)
```

## C++ 与 Java 的实现细节

对于每个结尾字母，合法连续串由长度唯一确定。长度较短的串都是最长串的后缀，因此只累计各字母最大长度的增量。时间 O(n)，固定字母表下空间 O(1)。

### C++

```cpp
class Solution {
public:
    int findSubstringInWraproundString(string s) {
        int best[26] = {}, prev = -2, len = 0, ans = 0;
        for (char c : s) {
            int x = c - 'a';
            len = (prev + 1) % 26 == x ? len + 1 : 1;
            if (len > best[x]) {
                ans += len - best[x];
                best[x] = len;
            }
            prev = x;
        }
        return ans;
    }
};
```

### Java

```java
class Solution {
    public int findSubstringInWraproundString(String s) {
        int[] best = new int[26];
        int prev = -2, len = 0, ans = 0;
        for (int i = 0; i < s.length(); i++) {
            int x = s.charAt(i) - 'a';
            len = (prev + 1) % 26 == x ? len + 1 : 1;
            if (len > best[x]) {
                ans += len - best[x];
                best[x] = len;
            }
            prev = x;
        }
        return ans;
    }
}
```

## 本地复核

Python 3 通过 3 + 65 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
