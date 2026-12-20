# 161. 相隔为 1 的编辑距离

中等 · 算法 · [原题](https://leetcode.cn/problems/one-edit-distance/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../160/README.md) · [下一题](../162/README.md)

判断两个字符串能否恰好通过一次插入、删除或替换变得相同。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0100-0199/0161.One%20Edit%20Distance/README.md)（CC BY-SA 4.0）核对题意和接口。方法签名依据公开资料整理，仍需与会员编辑器的当前模板核对。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](solution.py) | 会员题 · 仅本地 | — | — | — | — | — |
| [C++](solution.cpp) | 会员题 · 仅本地 | — | — | — | — | — |
| [Java](Solution.java) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 从第一次不同处确定唯一编辑类型

把较短的串放在前面，跳过公共前缀。长度相同时两边各跳过一个字符，长度差一时只跳过较长串的当前字符，随后逐字符核对。

### 为什么成立

一次编辑不能弥补两个以上的长度差。第一次失配处必须通过替换或跳过一个字符消除，之后就没有其他编辑机会。

时间复杂度为 `O(m+n)`，辅助空间为 `O(1)`。

### 边界条件

完全相等的两个串需要零次编辑，返回假。较短串恰是较长串前缀时，只要尾部多一位就成立。

### Python 3

```python
class Solution:
    def isOneEditDistance(self, s, t):
        if len(s) > len(t):
            s, t = t, s
        if len(t) - len(s) > 1:
            return False
        i = 0
        while i < len(s) and s[i] == t[i]:
            i += 1
        if i == len(s):
            return len(t) > len(s)
        j = i + (len(s) == len(t))
        k = i + 1
        while j < len(s) and s[j] == t[k]:
            j += 1
            k += 1
        return j == len(s)
```

## C++ 与 Java 的实现细节

先保证第一串较短，长度差超过一就排除。跳过公共前缀后，等长时各跳过一位，异长时只跳过较长串的一位。完全相同的串不符合恰好一次编辑。时间 O(m+n)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    bool isOneEditDistance(string s, string t) {
        if (s.size() > t.size()) s.swap(t);
        int m = s.size(), n = t.size();
        if (n - m > 1) return false;
        int i = 0;
        while (i < m && s[i] == t[i])
            i++;
        if (i == m) return n > m;
        if (m == n) i++;
        for (; i < m; i++)
            if (s[i] != t[i + n - m]) return false;
        return true;
    }
};
```

### Java

```java
class Solution {
    public boolean isOneEditDistance(String s, String t) {
        if (s.length() > t.length()) return isOneEditDistance(t, s);
        int m = s.length(), n = t.length();
        if (n - m > 1) return false;
        int i = 0;
        while (i < m && s.charAt(i) == t.charAt(i))
            i++;
        if (i == m) return n > m;
        if (m == n) i++;
        for (; i < m; i++)
            if (s.charAt(i) != t.charAt(i + n - m)) return false;
        return true;
    }
}
```

## 本地复核

Python 3 通过 3969 项断言、C++ 通过 0 + 15 组、Java 通过 0 + 15 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
