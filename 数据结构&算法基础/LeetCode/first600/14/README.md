# 14. 最长公共前缀

简单 · 算法 · [原题](https://leetcode.cn/problems/longest-common-prefix/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../13/README.md) · [下一题](../15/README.md)

寻找一组字符串共同拥有的最长开头。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/longest-common-prefix/submissions/764033353/) | 126/126 | 0 ms | 100.00% | 19.2 MB | 37.48% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 只比较字典序的两端

先求字典序最小和最大的两个字符串，再从左到右检查这两个字符串的相同部分。

### 为什么成立

所有共享给定前缀的字符串在字典序中组成一个连续区间。两端都有的前缀，中间元素也都具有。两端不同的下一位已经证明不能继续延伸。L 为总字符数。

时间复杂度为 `O(L + n)`，辅助空间为 `O(1)，不含输出`。

### 边界条件

若一个字符串为空，结果也为空。数组只含一个字符串时返回它本身。

### Python 3

```python
class Solution:
    def longestCommonPrefix(self, strs: list[str]) -> str:
        lo, hi = min(strs), max(strs)
        for i, (a, b) in enumerate(zip(lo, hi)):
            if a != b:
                return lo[:i]
        return lo[: min(len(lo), len(hi))]
```

## C++ 与 Java 的实现细节

以第一个词为基准逐个收缩可行前缀长度，只有返回时才切片。时间上界 O(S+n)，S 为总字符数，n 为词数，辅助空间 O(1)。

### C++

```cpp
class Solution {
public:
    string longestCommonPrefix(vector<string>& strs) {
        const auto& first = strs[0];
        int k = first.size();
        for (int i = 1; i < strs.size() && k; i++) {
            int j = 0;
            while (j < k && j < strs[i].size() && first[j] == strs[i][j]) ++j;
            k = j;
        }
        return first.substr(0, k);
    }
};
```

### Java

```java
class Solution {
    public String longestCommonPrefix(String[] strs) {
        String s = strs[0];
        int k = s.length();
        for (int i = 1; i < strs.length && k > 0; i++) {
            int j = 0;
            while (j < k && j < strs[i].length() && s.charAt(j) == strs[i].charAt(j)) j++;
            k = j;
        }
        return s.substring(0, k);
    }
}
```

## 本地复核

Python 3 通过 2 + 100 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
