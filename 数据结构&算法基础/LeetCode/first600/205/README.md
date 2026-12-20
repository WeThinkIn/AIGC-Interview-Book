# 205. 同构字符串

简单 · 算法 · [原题](https://leetcode.cn/problems/isomorphic-strings/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../204/README.md) · [下一题](../206/README.md)

判断两个等长字符串是否能通过字符间的一一替换互相得到。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/isomorphic-strings/submissions/764039593/) | 49/49 | 2 ms | 95.32% | 19.2 MB | 14.73% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 比较字符集合和位置配对集合的大小

将对应位置的字符组成二元组，统计不同配对的数量，再分别统计两边不同字符数。三者相等时存在双射。

### 为什么成立

每个原字符至少参与一组配对。配对数等于原字符数意味着每个原字符只有一个对应字符，另一边同理。两个方向都唯一，就得到一一映射。σ 为字符表大小。

时间复杂度为 `期望 O(n)`，辅助空间为 `O(min(n, σ²))`。

### 边界条件

只检查单方向会放过多个字符映射到相同字符的情形。非同构输入中，同一字符能参与多组配对，因此配对集合最多可以达到字符表大小的平方。

### Python 3

```python
class Solution:
    def isIsomorphic(self, s, t):
        if len(s) != len(t):
            return False
        return len(set(s)) == len(set(t)) == len(set(zip(s, t)))
```

## C++ 与 Java 的实现细节

同步记录两个字符上次出现的位置。如果位置不同，则一侧发生了另一侧没有的重复，无法保持双射。按题设 ASCII 字符集，时间 O(n)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    bool isIsomorphic(string s, string t) {
        int a[256] = {}, b[256] = {};
        for (int i = 0; i < s.size(); i++) {
            unsigned char x = s[i], y = t[i];
            if (a[x] != b[y]) return false;
            a[x] = b[y] = i + 1;
        }
        return true;
    }
};
```

### Java

```java
class Solution {
    public boolean isIsomorphic(String s, String t) {
        int[] a = new int[128], b = new int[128];
        for (int i = 0; i < s.length(); i++) {
            char x = s.charAt(i), y = t.charAt(i);
            if (a[x] != b[y])
                return false;
            a[x] = b[y] = i + 1;
        }
        return true;
    }
}
```

## 本地复核

Python 3 通过 3 + 64 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
