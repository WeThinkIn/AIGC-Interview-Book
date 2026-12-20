# 459. 重复的子字符串

简单 · 算法 · [原题](https://leetcode.cn/problems/repeated-substring-pattern/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../458/README.md) · [下一题](../460/README.md)

判断非空串能否由一个更短的非空子串重复若干次构成。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/repeated-substring-pattern/submissions/764050591/) | 134/134 | 2 ms | 72.95% | 19 MB | 87.16% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 在拼接串里寻找非整圈平移

拼接两份原串，从位置一开始查找原串。若在第二份串的起点之前就匹配成功，则存在非平凡的循环平移。

### 为什么成立

长度为 n 的串平移 d 位不变时，按模 n 重复走 d 步可把下标分成以 gcd(n,d) 为周期的类，同一类字符相同。反之重复串平移一个重复单元后显然不变。

时间复杂度为 `O(n)，按长串线性子串搜索计`，辅助空间为 `O(n)`。

### 边界条件

必须跳过起点零，并要求匹配位置严格小于原长度，排除两次平凡匹配。

### Python 3

```python
class Solution:
    def repeatedSubstringPattern(self, s):
        return (s + s).find(s, 1) < len(s)
```

## C++ 与 Java 的实现细节

前缀函数末项是最长真前后缀的长度。用总长减去它得到最短候选周期，再核对该周期能否整除原串且至少重复两次。时间和空间 O(n)。

### C++

```cpp
class Solution {
public:
    bool repeatedSubstringPattern(string s) {
        int n = s.size();
        vector<int> pi(n);
        for (int i = 1, j = 0; i < n; i++) {
            while (j > 0 && s[i] != s[j])
                j = pi[j - 1];
            if (s[i] == s[j]) j++;
            pi[i] = j;
        }
        int period = n - pi[n - 1];
        return period < n && n % period == 0;
    }
};
```

### Java

```java
class Solution {
    public boolean repeatedSubstringPattern(String s) {
        int n = s.length();
        int[] pi = new int[n];
        for (int i = 1, j = 0; i < n; i++) {
            while (j > 0 && s.charAt(i) != s.charAt(j))
                j = pi[j - 1];
            if (s.charAt(i) == s.charAt(j)) j++;
            pi[i] = j;
        }
        int period = n - pi[n - 1];
        return period < n && n % period == 0;
    }
}
```

## 本地复核

Python 3 通过 3 + 65 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
