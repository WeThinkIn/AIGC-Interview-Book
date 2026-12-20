# 242. 有效的字母异位词

简单 · 算法 · [原题](https://leetcode.cn/problems/valid-anagram/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../241/README.md) · [下一题](../243/README.md)

判断两个字符串包含的各个字符及其出现次数是否完全一致。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/valid-anagram/submissions/764040168/) | 56/56 | 6 ms | 95.13% | 19.2 MB | 59.71% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 比较两份字符频数表

长度不同时立即失败，否则分别统计各个字符的频数，再比较两份频数表。

### 为什么成立

重排字符不会改变出现次数，频数相同时也一定能够按目标顺序依次选取足够的字符。

时间复杂度为 `期望 O(n)`，辅助空间为 `O(σ)`。

### 边界条件

两个字符串原本相同也满足本题条件。字典计数可以支持 Unicode，σ 是不同字符的数量。

### Python 3

```python
from collections import Counter


class Solution:
    def isAnagram(self, s, t):
        return len(s) == len(t) and Counter(s) == Counter(t)
```

## C++ 与 Java 的实现细节

长度相等时从第一串的计数表逐个扣除第二串字母，任何负数都说明对应字母过多。题面仅有小写英文字母，时间 O(n)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    bool isAnagram(string s, string t) {
        if (s.size() != t.size()) return false;
        int count[26] = {};
        for (char c : s)
            ++count[c - 'a'];
        for (char c : t)
            if (--count[c - 'a'] < 0) return false;
        return true;
    }
};
```

### Java

```java
class Solution {
    public boolean isAnagram(String s, String t) {
        if (s.length() != t.length()) return false;
        int[] count = new int[26];
        for (int i = 0; i < s.length(); i++)
            count[s.charAt(i) - 'a']++;
        for (int i = 0; i < t.length(); i++)
            if (--count[t.charAt(i) - 'a'] < 0) return false;
        return true;
    }
}
```

## 本地复核

Python 3 通过 2 + 100 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
