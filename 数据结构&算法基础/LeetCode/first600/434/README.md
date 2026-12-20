# 434. 字符串中的单词数

简单 · 算法 · [原题](https://leetcode.cn/problems/number-of-segments-in-a-string/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../433/README.md) · [下一题](../435/README.md)

统计字符串中由连续非空格字符组成的单词段数。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/number-of-segments-in-a-string/submissions/764049291/) | 28/28 | 0 ms | 100.00% | 19 MB | 67.87% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 数每段非空白字符的开头

只在当前字符不是空格、且它位于开头或前一个字符为空格时累加。

### 为什么成立

每个非空格连续段都有且只有一个开始位置，这个条件正好识别所有这样的下标。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

标点也属于非空格字符。连续空格和末尾空格不会产生多余段。

### Python 3

```python
class Solution:
    def countSegments(self, s):
        count = 0
        for i, c in enumerate(s):
            if c != " " and (i == 0 or s[i - 1] == " "):
                count += 1
        return count
```

## C++ 与 Java 的实现细节

每个片段的开头都是非空格，且前面是空格或已到字符串首部。只统计这些开头，无须切分字符串。时间 O(n)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    int countSegments(string s) {
        int count = 0;
        for (int i = 0; i < s.size(); i++)
            if (s[i] != ' ' && (i == 0 || s[i - 1] == ' ')) count++;
        return count;
    }
};
```

### Java

```java
class Solution {
    public int countSegments(String s) {
        int count = 0;
        for (int i = 0; i < s.length(); i++)
            if (s.charAt(i) != ' ' && (i == 0 || s.charAt(i - 1) == ' ')) count++;
        return count;
    }
}
```

## 本地复核

Python 3 通过 2 + 65 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
