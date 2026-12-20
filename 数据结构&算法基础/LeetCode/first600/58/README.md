# 58. 最后一个单词的长度

简单 · 算法 · [原题](https://leetcode.cn/problems/length-of-last-word/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../57/README.md) · [下一题](../59/README.md)

求最后一个由非空格字符组成的单词的长度。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/length-of-last-word/submissions/764034807/) | 60/60 | 0 ms | 100.00% | 19 MB | 82.57% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 从末尾只扫描最后一个词

先从右侧跳过连续空格，将当前位置记作右开边界。再向左越过所有连续非空格字符。

### 为什么成立

第一次扫描排除了词后的空白，第二次停止在上一个分隔符之后或字符串开头。两个边界的差就是最后一段的长度。

时间复杂度为 `最坏 O(n)`，辅助空间为 `O(1)`。

### 边界条件

字符串尾部可以有多个空格。直接按一个空格切分并取最后一项可能得到空字符串。

### Python 3

```python
class Solution:
    def lengthOfLastWord(self, s: str) -> int:
        end = len(s)
        while end and s[end - 1] == " ":
            end -= 1
        i = end
        while i and s[i - 1] != " ":
            i -= 1
        return end - i
```

## C++ 与 Java 的实现细节

从右侧略过尾部空格，再数到首个分隔空格为止。无需切分文本，最坏时间 O(n)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    int lengthOfLastWord(string s) {
        int i = s.size();
        while (i > 0 && s[i - 1] == ' ') i--;
        int end = i;
        while (i > 0 && s[i - 1] != ' ') i--;
        return end - i;
    }
};
```

### Java

```java
class Solution {
    public int lengthOfLastWord(String s) {
        int i = s.length();
        while (i > 0 && s.charAt(i - 1) == ' ') i--;
        int end = i;
        while (i > 0 && s.charAt(i - 1) != ' ') i--;
        return end - i;
    }
}
```

## 本地复核

Python 3 通过 3 + 100 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
