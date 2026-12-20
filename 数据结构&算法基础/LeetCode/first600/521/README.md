# 521. 最长特殊序列 Ⅰ

简单 · 算法 · [原题](https://leetcode.cn/problems/longest-uncommon-subsequence-i/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../520/README.md) · [下一题](../522/README.md)

找只属于两个字符串中一个的最长子序列长度。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/longest-uncommon-subsequence-i/submissions/764053548/) | 41/41 | 0 ms | 100.00% | 18.9 MB | 97.62% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 直接比较两个完整字符串

相同就无解，否则选择长度较大的整个字符串。

### 为什么成立

长度不同，较长串不可能是较短串的子序列。等长时，若一串包含另一整串就必须逐位相同。整个较长串也已经达到长度上限。

时间复杂度为 `O(min(m,n))`，辅助空间为 `O(1)`。

### 边界条件

相等时所有子序列都共有，应返回负一。

### Python 3

```python
class Solution:
    def findLUSlength(self, a, b):
        return -1 if a == b else max(len(a), len(b))
```

## C++ 与 Java 的实现细节

两串相同就没有独有子序列。若两串不同，较长的整串不可能是另一个串的子序列，等长时也成立。最坏时间 O(n)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    int findLUSlength(string a, string b) {
        return a == b ? -1 : (int)max(a.size(), b.size());
    }
};
```

### Java

```java
class Solution {
    public int findLUSlength(String a, String b) {
        return a.equals(b) ? -1 : Math.max(a.length(), b.length());
    }
}
```

## 本地复核

Python 3 通过 3 + 50 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
