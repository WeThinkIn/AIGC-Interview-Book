# 151. 反转字符串中的单词

中等 · 算法 · [原题](https://leetcode.cn/problems/reverse-words-in-a-string/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../150/README.md) · [下一题](../152/README.md)

把句子中的单词次序反转，清除多余空格并保留单词内部的字符顺序。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/reverse-words-in-a-string/submissions/764038490/) | 62/62 | 0 ms | 100.00% | 19.2 MB | 41.75% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 先切分有效单词，再逆序连接

不传分隔符调用 split，自动略去连续空白和首尾空白。逆序遍历切分后的单词，用单个空格连接。

### 为什么成立

每个非空词段在切分后恰好出现一次。对词段列表倒序不会改变单词内部的拼写，统一连接后词间恰有一个空格。

时间复杂度为 `O(n)`，辅助空间为 `O(n)`。

### 边界条件

全空格输入得到空字符串。指定单个空格作为 split 参数会产生额外空项。

### Python 3

```python
class Solution:
    def reverseWords(self, message):
        return " ".join(reversed(message.split()))
```

## C++ 与 Java 的实现细节

C++ 在传入的字符串上压缩空格，逐词反转后再整体反转。Java 从右端向前找单词边界，直接追加原串区间。时间 O(n)，C++ 复用原缓冲，Java 额外使用 O(n) 结果缓冲。

### C++

```cpp
class Solution {
public:
    string reverseWords(string s) {
        int w = 0, n = s.size();
        for (int i = 0; i < n;) {
            if (s[i] == ' ') {
                i++;
                continue;
            }
            if (w) s[w++] = ' ';
            int start = w;
            while (i < n && s[i] != ' ') s[w++] = s[i++];
            reverse(s.begin() + start, s.begin() + w);
        }
        s.resize(w);
        reverse(s.begin(), s.end());
        return s;
    }
};
```

### Java

```java
class Solution {
    public String reverseWords(String s) {
        StringBuilder out = new StringBuilder(s.length());
        int end = s.length();
        while (end > 0) {
            while (end > 0 && s.charAt(end - 1) == ' ') end--;
            if (end == 0)
                break;
            int begin = end - 1;
            while (begin > 0 && s.charAt(begin - 1) != ' ') begin--;
            if (out.length() != 0)
                out.append(' ');
            out.append(s, begin, end);
            end = begin;
        }
        return out.toString();
    }
}
```

## 本地复核

Python 3 通过 3 + 70 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
