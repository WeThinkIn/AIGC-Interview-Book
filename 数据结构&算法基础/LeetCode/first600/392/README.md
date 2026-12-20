# 392. 判断子序列

简单 · 算法 · [原题](https://leetcode.cn/problems/is-subsequence/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../391/README.md) · [下一题](../393/README.md)

判断能否从长串删除若干字符而保序得到目标串。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/is-subsequence/submissions/764047331/) | 23/23 | 0 ms | 100.00% | 19 MB | 85.74% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 让匹配共享一个单向迭代器

为长串创建一个迭代器，逐个查找目标字符。每次匹配都会消耗直到该字符为止的输入，下次从其后继续。

### 为什么成立

把每个目标字符放到当前可用的最早位置，给余下字符保留的后缀最长。任意可行匹配都可逐步前移至这个选择。

时间复杂度为 `O(m+n)`，辅助空间为 `O(1)`。

### 边界条件

全部查询必须共享同一个迭代器。目标串为空时自然返回真。

### Python 3

```python
class Solution:
    def isSubsequence(self, s, t):
        it = iter(t)
        return all(c in it for c in s)
```

## C++ 与 Java 的实现细节

每个待匹配字符总选目标串中最早可用的位置，后续字符因此有尽量大的可选区间。只需向前扫描，时间 O(m+n)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    bool isSubsequence(string s, string t) {
        int i = 0;
        for (char c : t)
            if (i < s.size() && c == s[i]) i++;
        return i == s.size();
    }
};
```

### Java

```java
class Solution {
    public boolean isSubsequence(String s, String t) {
        int i = 0;
        for (int j = 0; j < t.length() && i < s.length(); j++)
            if (s.charAt(i) == t.charAt(j)) i++;
        return i == s.length();
    }
}
```

## 本地复核

Python 3 通过 2 + 75 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
